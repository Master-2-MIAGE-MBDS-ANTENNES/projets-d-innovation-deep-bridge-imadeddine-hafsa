import { lazy, Suspense, useEffect, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Activity,
  BadgeCheck,
  ChevronDown,
  CircleAlert,
  CircleCheck,
  FileSearch,
  MonitorCog,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Stethoscope,
} from "lucide-react";
import { api } from "./api";
import {
  libelleCote,
  libelleEvenement,
  libelleStatut,
  conclusionStenose,
  nombreFrancais,
  orientationClinique,
} from "./formatters";
import type {
  BilateralCarotidResult,
  BilateralSideResult,
  CaseDetail,
  CaseSummary,
  DecisionSupportResult,
} from "./types";
import { useAnalysisEvents } from "./useAnalysisEvents";

const MedicalImagingWorkspace = lazy(() =>
  import("./components/MedicalImagingWorkspace").then((module) => ({
    default: module.MedicalImagingWorkspace,
  })),
);

function patientLabel(caseUid: string, cases: CaseSummary[]): string {
  const index = cases.findIndex((item) => item.case_uid === caseUid);
  return index >= 0 ? `Patient / Cas ${index + 1}` : "Patient / Cas";
}

function useDesktopWorkspace(): boolean {
  const [matches, setMatches] = useState(() =>
    window.matchMedia("(min-width: 860px)").matches,
  );
  useEffect(() => {
    const query = window.matchMedia("(min-width: 860px)");
    const update = () => setMatches(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  return matches;
}

function StatusPill({
  tone,
  children,
}: {
  tone: "pass" | "warn" | "info";
  children: React.ReactNode;
}) {
  return <span className={`status-pill ${tone}`}>{children}</span>;
}

function CaseRail({
  detail,
  cases,
  selectedCaseUid,
  onSelectCase,
}: {
  detail: CaseDetail;
  cases: CaseSummary[];
  selectedCaseUid: string;
  onSelectCase: (caseUid: string) => void;
}) {
  const hasEvidence = (name: string) => detail.available_evidence.includes(name);
  const statusItem = (
    available: boolean,
    title: string,
    complete: string,
    missing: string,
  ) => (
    <li className={available ? "complete" : "pending"}>
      {available ? <CircleCheck size={15} /> : <CircleAlert size={15} />}
      <span>
        <strong>{title}</strong>
        <small>{available ? complete : missing}</small>
      </span>
    </li>
  );

  return (
    <aside className="case-rail">
      <div className="product-mark">
        <span>DB</span>
        <div><strong>DeepBridge</strong><small>Poste de recherche</small></div>
      </div>
      <div className="rail-section-label">CAS ACTIF</div>
      {cases.map((item) => (
        <button
          className={`case-row ${item.case_uid === selectedCaseUid ? "active" : ""}`}
          type="button"
          aria-current={item.case_uid === selectedCaseUid ? "true" : undefined}
          onClick={() => onSelectCase(item.case_uid)}
          key={item.case_uid}
        >
          <span className="case-icon"><Activity size={16} /></span>
          <span>
            <strong>{patientLabel(item.case_uid, cases)}</strong>
            <small>CTA · {libelleStatut(item.workflow_state).toLowerCase()}</small>
          </span>
          <ChevronDown size={14} />
        </button>
      ))}
      <div className="case-facts">
        <div><span>Matrice</span><strong>{detail.source.dimensions.join(" × ")}</strong></div>
        <div><span>Espacement</span><strong>{detail.source.spacing_mm.map((value) => value.toFixed(3)).join(" × ")} mm</strong></div>
      </div>
      <div className="rail-section-label">ÉTAT DU CAS</div>
      <ol className="case-status-list">
        <li className="complete">
          <CircleCheck size={15} />
          <span><strong>Intégrité de la source</strong><small>SHA-256 vérifié</small></span>
        </li>
        {statusItem(hasEvidence("TOTALSEGMENTATOR"), "TotalSegmentator", "4 structures · résolution native", "Non exécuté · GPU NVIDIA compatible requis")}
        {statusItem(hasEvidence("CAROTID_SPECIFIC_SEGMENTATION"), "CarotidAnalyzer", "Masques propres au cas vérifiés", "Non exécuté pour ce cas")}
        {statusItem(hasEvidence("MEASUREMENT_SURFACE"), "Surfaces géométriques", "Importées · QC maillage validé", "Indisponibles")}
        {statusItem(hasEvidence("CENTERLINE") && hasEvidence("CROSS_SECTIONS"), "Centerlines et sections", "Validation indépendante · volume natif", "Indisponibles")}
      </ol>
      <div className="rail-spacer" />
    </aside>
  );
}

export function CarotidSideCard({ side }: { side: BilateralSideResult }) {
  const conclusion = conclusionStenose(side);
  const measured = side.stenosis_pct != null && Number.isFinite(side.stenosis_pct);
  const boundsAvailable = side.nascet.lower_bound_pct != null && side.nascet.upper_bound_pct != null;
  const sideName = side.side === "left" ? "gauche" : "droite";
  return (
    <article className={`side-result-card ${side.side}`} aria-label={`Carotide ${sideName}`}>
      <h3 className="side-result-title">Carotide {sideName}</h3>
      <div className="nascet-number">
        <strong>{nombreFrancais(side.stenosis_pct)}{measured && <small> %</small>}</strong>
        <span>Rétrécissement estimé<br />Méthode NASCET</span>
      </div>
      <p className={`side-conclusion ${conclusion.tone}`}>{conclusion.title}</p>
      <p className="side-explanation">{conclusion.explanation}</p>
      {measured && boundsAvailable && (
        <div className="uncertainty-range"><span>Plage d’incertitude</span><strong>{nombreFrancais(side.nascet.lower_bound_pct)}–{nombreFrancais(side.nascet.upper_bound_pct)} %</strong></div>
      )}
      <details className="measurement-details">
        <summary>Voir les mesures</summary>
        <dl className="result-facts">
          <div><dt>Diamètre minimal (Dmin)</dt><dd>{nombreFrancais(side.nascet.d_min_mm, 2)} mm</dd></div>
          <div><dt>Diamètre de référence (Dref)</dt><dd>{nombreFrancais(side.nascet.d_reference_mm, 2)} mm</dd></div>
          <div><dt>Volume de plaque</dt><dd>{nombreFrancais(side.plaque_volume_mm3)} mm³</dd></div>
          <div><dt>Seuil de 70 %</dt><dd>{libelleStatut(side.nascet.threshold_70_status)}</dd></div>
          <div><dt>ECST</dt><dd>{side.ecst.value_pct == null ? "Non calculable" : `${nombreFrancais(side.ecst.value_pct)} %`}</dd></div>
        </dl>
        {boundsAvailable && <p>La plage traduit l’incertitude physique des mesures liée aux images. Ce n’est pas un intervalle de confiance statistique.</p>}
        <p>{side.interpretation}</p>
      </details>
    </article>
  );
}

function IntelligenceRail({
  detail,
  decision,
  bilateral,
  onCreateReview,
  reviewPending,
}: {
  detail: CaseDetail;
  decision: DecisionSupportResult;
  bilateral: BilateralCarotidResult;
  onCreateReview: () => void;
  reviewPending: boolean;
}) {
  const geometryAvailable = detail.available_evidence.includes("CENTERLINE");
  const sides = [bilateral.left, bilateral.right];

  return (
    <aside className="intelligence-rail">
      <section className="side-results" aria-label="Résultats carotidiens bilatéraux">
        {sides.map((side) => <CarotidSideCard key={side.side} side={side} />)}
      </section>
      <section className="decision-section">
        <div className="rail-title"><h3>Orientation clinique</h3></div>
        <p className="decision-copy">{orientationClinique(decision.recommendation_status)}</p>
        <p className="decision-context">À interpréter avec les symptômes et le contexte clinique, par un spécialiste.</p>
        <dl className="confidence-list">
          <div><dt>Risque de complication</dt><dd>{decision.complication_risk_pct == null ? "Non estimé" : `${nombreFrancais(decision.complication_risk_pct)} %`}</dd></div>
          <div><dt>Probabilité sans complication</dt><dd>{decision.success_without_complication_pct == null ? "Non estimée" : `${nombreFrancais(decision.success_without_complication_pct)} %`}</dd></div>
        </dl>
      </section>
      <details className="technical-details">
        <summary>Méthode et qualité des résultats</summary>
        <div className="technical-details-body">
          <p>{decision.recommendation_explanation}</p>
          <p><strong>Géométrie :</strong> {geometryAvailable ? "preuves disponibles ; état détaillé par côté ci-dessous" : "indisponible"}.</p>
          {detail.sides.map((side) => <p key={side.side}><strong>{libelleCote(side.side)} :</strong> {side.geometry_evidence?.number_of_valid_sections ?? 0} sections valides · centerline {side.geometry_evidence?.centerline_length_mm?.toFixed(1) ?? "—"} mm.</p>)}
          <p><strong>ECST :</strong> le diamètre original du bulbe n’est pas établi. <strong>Risque clinique :</strong> la définition de l’événement postopératoire à prédire reste à confirmer.</p>
          <p><strong>Provenance :</strong> {detail.case_uid}</p>
          <button type="button" disabled={reviewPending} onClick={onCreateReview}><FileSearch size={13} /> Enregistrer la revue</button>
        </div>
      </details>
    </aside>
  );
}

function MobileReview({ detail, decision, bilateral, displayName, cases, onSelectCase }: { detail: CaseDetail; decision: DecisionSupportResult; bilateral: BilateralCarotidResult; displayName: string; cases: CaseSummary[]; onSelectCase: (caseUid: string) => void }) {
  const geometryAvailable = detail.available_evidence.includes("CENTERLINE");
  const masksAvailable = detail.available_evidence.includes("TOTALSEGMENTATOR");
  return (
    <main className="mobile-review">
      <header><div className="product-mark"><span>DB</span><div><strong>DeepBridge</strong><small>Revue des preuves</small></div></div><StatusPill tone="info">LOCAL</StatusPill></header>
      <section className="mobile-case-card">
        <label className="mobile-case-selector">
          <span>Examen</span>
          <select aria-label="Choisir un examen" value={detail.case_uid} onChange={(event) => onSelectCase(event.target.value)}>
            {cases.map((item) => <option key={item.case_uid} value={item.case_uid}>{patientLabel(item.case_uid, cases)}</option>)}
          </select>
        </label>
        <h1>{displayName}</h1>
        <p>{detail.source.dimensions.join(" × ")} · CTA native</p>
        <div><StatusPill tone="pass">SOURCE VÉRIFIÉE</StatusPill><StatusPill tone={masksAvailable ? "pass" : "warn"}>{masksAvailable ? "4 MASQUES VALIDÉS" : "MASQUES INDISPONIBLES"}</StatusPill></div>
      </section>
      <section className="mobile-message"><MonitorCog size={20} /><div><strong>Résultats sur mobile · imagerie sur ordinateur</strong><p>Pour parcourir les coupes et manipuler les vues 3D, ouvrez cet examen sur un écran d’ordinateur.</p></div></section>
      <section className="mobile-result">
        <div className="rail-title"><h2>Analyse carotidienne</h2><StatusPill tone={geometryAvailable ? "pass" : "warn"}>{geometryAvailable ? "GÉOMÉTRIE VALIDÉE" : "CTA SEULE"}</StatusPill></div>
        <p>{bilateral.bilateral.interpretation}</p>
        <dl className="mobile-status">
          {[bilateral.left, bilateral.right].map((side) => <div key={side.side}><dt>Carotide {libelleCote(side.side).toLowerCase()}</dt><dd>{side.stenosis_pct?.toFixed(1) ?? "—"} % · {side.nascet.lower_bound_pct?.toFixed(1) ?? "—"}–{side.nascet.upper_bound_pct?.toFixed(1) ?? "—"} %</dd></div>)}
          <div><dt>ECST</dt><dd>Non calculable</dd></div>
        </dl>
      </section>
      <section className="mobile-result">
        <div className="rail-title"><h2>Aide à la décision</h2><StatusPill tone="info">IMAGERIE SEULE</StatusPill></div>
        <p>{libelleStatut(decision.recommendation_status)} — statut symptomatique et avis spécialisé requis.</p>
        <div className="research-warning"><Stethoscope size={16} /> Usage de recherche uniquement. Interprétation par un spécialiste requise.</div>
      </section>
    </main>
  );
}

export default function App() {
  const isDesktop = useDesktopWorkspace();
  const [selectedCaseUid, setSelectedCaseUid] = useState<string | null>(null);
  const [analysisId, setAnalysisId] = useState<string | null>(null);
  const [leftRailOpen, setLeftRailOpen] = useState(() => window.innerWidth >= 1180);
  const [rightRailOpen, setRightRailOpen] = useState(true);
  const casesQuery = useQuery({ queryKey: ["cases"], queryFn: api.cases });

  useEffect(() => {
    const cases = casesQuery.data;
    if (!cases?.length) return;
    if (!selectedCaseUid || !cases.some((item) => item.case_uid === selectedCaseUid)) {
      setSelectedCaseUid(cases[0].case_uid);
    }
  }, [casesQuery.data, selectedCaseUid]);

  const caseUid = selectedCaseUid ?? casesQuery.data?.[0]?.case_uid;
  const detailQuery = useQuery({ queryKey: ["case", caseUid], queryFn: () => api.case(caseUid!), enabled: Boolean(caseUid) });
  const imagingQuery = useQuery({ queryKey: ["imaging", caseUid], queryFn: () => api.imaging(caseUid!), enabled: Boolean(caseUid && isDesktop), staleTime: Number.POSITIVE_INFINITY });
  const geometryQuery = useQuery({ queryKey: ["geometry", caseUid], queryFn: () => api.geometry(caseUid!), enabled: Boolean(caseUid && isDesktop), staleTime: Number.POSITIVE_INFINITY });
  const carotidQuery = useQuery({ queryKey: ["carotid-result", caseUid], queryFn: () => api.carotidResult(caseUid!), enabled: Boolean(caseUid) });
  const decisionQuery = useQuery({ queryKey: ["decision-support", caseUid], queryFn: () => api.decisionSupport(caseUid!), enabled: Boolean(caseUid) });
  const action = useMutation({
    mutationFn: () => api.createAnalysis(caseUid!, "REVIEW_EXISTING_STATE"),
    onSuccess: (analysis) => setAnalysisId(analysis.analysis_id),
  });
  const analysisEvents = useAnalysisEvents(analysisId);

  if (casesQuery.isLoading || detailQuery.isLoading || decisionQuery.isLoading || carotidQuery.isLoading || (isDesktop && geometryQuery.isLoading)) {
    return <div className="full-state" role="status"><span className="loading-ring" /><strong>Ouverture de l’examen…</strong></div>;
  }
  if (!casesQuery.error && casesQuery.data?.length === 0) {
    return (
      <div className="full-state no-data-state">
        <FileSearch size={32} />
        <h1>Aucun examen installé</h1>
        <p>Ajoutez un examen et ses résultats pour commencer.</p>
        <small>Les étapes sont décrites dans le guide d’installation.</small>
      </div>
    );
  }
  if (!detailQuery.data || !decisionQuery.data || !carotidQuery.data || casesQuery.error || detailQuery.error || carotidQuery.error || (isDesktop && geometryQuery.error)) {
    return <div className="full-state error-state" role="alert"><CircleAlert size={28} /><h1>Impossible d’ouvrir l’examen</h1><p>Vérifiez que le serveur DeepBridge est démarré et que les fichiers de l’examen sont accessibles.</p></div>;
  }

  const detail = detailQuery.data;
  const decision = decisionQuery.data;
  const displayName = patientLabel(detail.case_uid, casesQuery.data ?? []);
  if (!isDesktop) return <MobileReview detail={detail} decision={decision} bilateral={carotidQuery.data} displayName={displayName} cases={casesQuery.data ?? []} onSelectCase={setSelectedCaseUid} />;

  return (
    <div className={`workstation-shell ${leftRailOpen ? "" : "case-rail-collapsed"}`}>
      {leftRailOpen && (
        <CaseRail
          detail={detail}
          cases={casesQuery.data ?? []}
          selectedCaseUid={detail.case_uid}
          onSelectCase={setSelectedCaseUid}
        />
      )}
      <main className="workstation-main">
        <span className="sr-only" role="status" aria-live="polite">
          {analysisEvents.events.length ? libelleEvenement(analysisEvents.events.at(-1)?.message) : ""}
        </span>
        <header className="workstation-topbar">
          <div className="case-context">
            <button
              type="button"
              aria-label={leftRailOpen ? "Masquer la liste des patients" : "Afficher la liste des patients"}
              aria-expanded={leftRailOpen}
              onClick={() => setLeftRailOpen((open) => !open)}
            >
              {leftRailOpen ? <PanelLeftClose size={16} /> : <PanelLeftOpen size={16} />}
            </button>
            <div><span>ANGIOSCANNER CAROTIDIEN</span><strong>{displayName}</strong></div>
            <StatusPill tone="pass"><BadgeCheck size={12} /> VÉRIFIÉ</StatusPill>
          </div>
          <div className="runtime-context">
            <button
              className="panel-toggle"
              type="button"
              aria-label={rightRailOpen ? "Masquer les résultats" : "Afficher les résultats"}
              aria-expanded={rightRailOpen}
              onClick={() => setRightRailOpen((open) => !open)}
            >
              {rightRailOpen ? <PanelRightClose size={14} /> : <PanelRightOpen size={14} />}
              <span>{rightRailOpen ? "Masquer les résultats" : "Afficher les résultats"}</span>
            </button>
            <span className="research-only">RECHERCHE</span>
          </div>
        </header>
        <section className="workstation-heading">
          <div>
            <h1>Analyse carotidienne</h1>
          </div>
        </section>
        {action.error && <div className="action-notice" role="status"><CircleAlert size={15} /><span>{action.error.message.includes("409") ? "Le contrat d’import géométrique n’est pas satisfait. Aucun état n’a changé et aucune inférence n’a été lancée." : "L’action locale n’a pas pu être terminée. Consultez le journal de l’API."}</span></div>}
        <div className={`workstation-body ${rightRailOpen ? "" : "results-collapsed"}`}>
          <div className="imaging-column">
            {imagingQuery.isLoading && <div className="viewer-placeholder"><span className="loading-ring" /><strong>Préparation des images…</strong></div>}
            {imagingQuery.error && <div className="viewer-placeholder error" role="alert"><CircleAlert size={22} /><strong>Impossible de charger les images</strong><span>Vérifiez la présence des fichiers et leur intégrité.</span></div>}
            {imagingQuery.data && geometryQuery.data && (
              <Suspense fallback={<div className="viewer-placeholder"><span className="loading-ring" />Ouverture du visualiseur…</div>}>
                <MedicalImagingWorkspace key={caseUid} manifest={imagingQuery.data} geometry={geometryQuery.data} />
              </Suspense>
            )}
          </div>
          {rightRailOpen && (
            <IntelligenceRail detail={detail} decision={decision} bilateral={carotidQuery.data} onCreateReview={() => action.mutate()} reviewPending={action.isPending} />
          )}
        </div>
      </main>
    </div>
  );
}
