import { useEffect, useMemo, useRef, useState } from "react";
import {
  Crosshair,
  Hand,
  LoaderCircle,
  Maximize2,
  Minimize2,
  PanelRightClose,
  PanelRightOpen,
  RotateCcw,
  SlidersHorizontal,
  ZoomIn,
} from "lucide-react";
import type { CaseImagingManifest, GeometryEvidenceManifest } from "../types";
import { GeometryViewport } from "./GeometryViewport";
import {
  createCornerstoneViewer,
  type CornerstoneViewerHandle,
  type LayerState,
  type ViewerTool,
} from "../viewer/cornerstoneRuntime";

const STRUCTURE_GROUPS = [
  {
    title: "REPÈRES ARTÉRIELS",
    structures: [
      { label: 1, short: "ACC G", long: "Carotide commune · gauche", color: "#29c7ef", status: "VALIDÉ" },
      { label: 2, short: "ACI G", long: "Carotide interne · gauche", color: "#7874fb", status: "VALIDÉ" },
      { label: 3, short: "ACC D", long: "Carotide commune · droite", color: "#faa334", status: "VALIDÉ" },
      { label: 4, short: "ACI D", long: "Carotide interne · droite", color: "#ed4f7a", status: "VALIDÉ" },
    ],
  },
  {
    title: "LUMEN ET PLAQUE",
    structures: [
      { label: 5, short: "LUMEN G", long: "Lumen carotidien · gauche", color: "#23dce9", status: "À VÉRIFIER" },
      { label: 6, short: "PLAQUE G", long: "Plaque · gauche", color: "#ffd24a", status: "À VÉRIFIER" },
      { label: 7, short: "LUMEN D", long: "Lumen carotidien · droite", color: "#ff8037", status: "À VÉRIFIER" },
      { label: 8, short: "PLAQUE D", long: "Plaque · droite", color: "#f4539d", status: "À VÉRIFIER" },
    ],
  },
] as const;

const ALL_LABELS = STRUCTURE_GROUPS.flatMap((group) =>
  group.structures.map((structure) => structure.label),
);

const INITIAL_LAYERS: LayerState = {
  visible: Object.fromEntries(ALL_LABELS.map((label) => [label, true])),
  totalSegOpacity: 0.38,
  secondModelOpacity: 0.78,
};

function ViewportFrame({
  title,
  refCallback,
  orientation,
  className = "",
}: {
  title: string;
  refCallback: (element: HTMLDivElement | null) => void;
  orientation: [string, string, string, string];
  className?: string;
}) {
  return (
    <div className={`medical-viewport ${className}`}>
      <div className="viewport-title"><strong>{title}</strong></div>
      <div className="cornerstone-host" ref={refCallback} />
      <span className="orientation top">{orientation[0]}</span>
      <span className="orientation right">{orientation[1]}</span>
      <span className="orientation bottom">{orientation[2]}</span>
      <span className="orientation left">{orientation[3]}</span>
    </div>
  );
}

export function MedicalImagingWorkspace({
  manifest,
  geometry,
}: {
  manifest: CaseImagingManifest;
  geometry: GeometryEvidenceManifest;
}) {
  const elements = useRef<Record<string, HTMLDivElement | null>>({});
  const viewer = useRef<CornerstoneViewerHandle | null>(null);
  const [tool, setTool] = useState<ViewerTool>("WindowLevel");
  const [layers, setLayers] = useState<LayerState>(INITIAL_LAYERS);
  const [progress, setProgress] = useState("Préparation du visualiseur médical local…");
  const [error, setError] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const geometryAvailable = geometry.status === "AVAILABLE";
  const overlaysAvailable = manifest.segmentations.length > 0;
  const visibleGroups = STRUCTURE_GROUPS.filter((_, index) =>
    index === 0 ? Boolean(manifest.viewer_labelmap) : Boolean(manifest.second_model_labelmap),
  );
  const [view3d, setView3d] = useState<"masks" | "surfaces">(
    geometryAvailable ? "surfaces" : "masks",
  );
  const [layersPanelOpen, setLayersPanelOpen] = useState(false);
  const [focus3d, setFocus3d] = useState(false);

  const elementRefs = useMemo(
    () => ({
      axial: (value: HTMLDivElement | null) => { elements.current.axial = value; },
      coronal: (value: HTMLDivElement | null) => { elements.current.coronal = value; },
      sagittal: (value: HTMLDivElement | null) => { elements.current.sagittal = value; },
      volume3d: (value: HTMLDivElement | null) => { elements.current.volume3d = value; },
    }),
    [],
  );

  useEffect(() => {
    let cancelled = false;
    const hosts = elements.current;
    if (!hosts.axial || !hosts.coronal || !hosts.sagittal || !hosts.volume3d) return;
    setError(null);
    setReady(false);
    void createCornerstoneViewer(
      manifest,
      {
        axial: hosts.axial,
        coronal: hosts.coronal,
        sagittal: hosts.sagittal,
        volume3d: hosts.volume3d,
      },
      INITIAL_LAYERS,
      (message) => { if (!cancelled) setProgress(message); },
    ).then((handle) => {
      if (cancelled) {
        handle.destroy();
        return;
      }
      viewer.current = handle;
      setReady(true);
    }).catch((reason: unknown) => {
      if (!cancelled) {
        const message = reason instanceof Error ? reason.message : "erreur inconnue du visualiseur";
        setError(`Cornerstone n’a pas pu charger les volumes locaux vérifiés : ${message}`);
      }
    });
    const resize = () => viewer.current?.resize();
    window.addEventListener("resize", resize);
    return () => {
      cancelled = true;
      window.removeEventListener("resize", resize);
      viewer.current?.destroy();
      viewer.current = null;
    };
  }, [manifest]);

  const selectTool = (next: ViewerTool) => {
    setTool(next);
    viewer.current?.setPrimaryTool(next);
  };

  const select3d = (next: "masks" | "surfaces") => {
    setView3d(next);
    window.requestAnimationFrame(() => viewer.current?.resize());
  };

  const toggle3dFocus = () => {
    setFocus3d((current) => !current);
    window.requestAnimationFrame(() => viewer.current?.resize());
  };

  const updateLayers = (next: LayerState) => {
    setLayers(next);
    viewer.current?.updateLayers(next);
  };

  const applyFilter = (labels: number[]) => updateLayers({
    ...layers,
    visible: Object.fromEntries(
      ALL_LABELS.map((label) => [label, labels.includes(label)]),
    ),
  });

  const tools: Array<{ name: ViewerTool; label: string; icon: typeof Hand }> = [
    { name: "WindowLevel", label: "Fenêtrage", icon: SlidersHorizontal },
    { name: "Pan", label: "Déplacer", icon: Hand },
    { name: "Zoom", label: "Zoom", icon: ZoomIn },
    { name: "Crosshairs", label: "Réticule", icon: Crosshair },
  ];

  return (
    <section className="imaging-workspace" aria-label="Espace local de visualisation CTA">
      <div className="viewer-toolbar">
        <div className="tool-cluster" aria-label="Outils du visualiseur">
          {tools.map(({ name, label, icon: Icon }) => (
            <button
              type="button"
              className={tool === name ? "active" : ""}
              aria-pressed={tool === name}
              disabled={!ready}
              onClick={() => selectTool(name)}
              key={name}
            ><Icon size={14} /><span>{label}</span></button>
          ))}
          <button type="button" disabled={!ready} onClick={() => viewer.current?.reset()}>
            <RotateCcw size={14} /><span>Réinitialiser</span>
          </button>
        </div>
        <div className="viewer-panel-controls">
          <button
            type="button"
            aria-expanded={layersPanelOpen}
            aria-controls="segmentation-layers"
            onClick={() => setLayersPanelOpen((open) => !open)}
          >
            {layersPanelOpen ? <PanelRightClose size={14} /> : <PanelRightOpen size={14} />}
            <span>{layersPanelOpen ? "Masquer les couches" : "Afficher les couches"}</span>
          </button>
        </div>
      </div>

      <div className={`viewer-stage ${layersPanelOpen ? "" : "layers-collapsed"}`}>
        <div className={`viewport-matrix ${focus3d ? "focus-3d" : ""}`}>
          <ViewportFrame title="AXIAL" refCallback={elementRefs.axial} orientation={["A", "L", "P", "R"]} />
          <ViewportFrame title="CORONAL" refCallback={elementRefs.coronal} orientation={["S", "L", "I", "R"]} />
          <ViewportFrame title="SAGITTAL" refCallback={elementRefs.sagittal} orientation={["S", "P", "I", "A"]} />
          <div className="medical-viewport volume-viewport">
            <div className="viewport-title"><strong>{view3d === "surfaces" ? "GÉOMÉTRIE 3D" : "MASQUES 3D"}</strong></div>
            <div className={`cornerstone-host ${view3d === "surfaces" ? "surface-hidden" : ""}`} ref={elementRefs.volume3d} />
            {view3d === "surfaces" && (
              <GeometryViewport
                geometry={geometry}
                expanded={focus3d}
                onSelectWorld={(world) => viewer.current?.focusWorld(world)}
              />
            )}
            {!geometryAvailable && !overlaysAvailable && (
              <div className="viewer-loading" role="status">
                <strong>CTA seule</strong>
                <span>Aucune segmentation ou géométrie 3D propre à ce cas n’est disponible.</span>
              </div>
            )}
            <div className="three-d-switch" aria-label="Mode de preuve 3D">
              <button type="button" disabled={!overlaysAvailable} className={view3d === "masks" ? "active" : ""} onClick={() => select3d("masks")}>Masques</button>
              <button type="button" disabled={!geometryAvailable} className={view3d === "surfaces" ? "active" : ""} onClick={() => select3d("surfaces")}>Surfaces</button>
              <button
                type="button"
                className={focus3d ? "active" : ""}
                aria-label={focus3d ? "Restaurer les quatre vues" : "Agrandir la géométrie 3D"}
                aria-pressed={focus3d}
                onClick={toggle3dFocus}
              >
                {focus3d ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
                <span>{focus3d ? "Restaurer" : "Agrandir"}</span>
              </button>
            </div>
            <span className="orientation top">S</span><span className="orientation bottom">I</span>
          </div>
        </div>

        {!ready && !error && (
          <div className="viewer-loading" role="status">
            <LoaderCircle size={22} />
            <strong>Chargement des images</strong>
            <span>{progress}</span>
          </div>
        )}
        {error && (
          <div className="viewer-loading viewer-error" role="alert">
            <Maximize2 size={22} />
            <strong>Visualiseur médical indisponible</strong>
            <span>{error}</span>
          </div>
        )}

        {layersPanelOpen && <aside id="segmentation-layers" className="layer-inspector" aria-label="Couches de segmentation">
          <div className="layer-heading">
            <div><span>SEGMENTATION</span><strong>Couches vérifiées</strong></div>
            <small>{manifest.segmentations.length} MASQUES</small>
          </div>
          <div className="layer-list">
            {visibleGroups.map((group) => (
              <div className="layer-group" key={group.title}>
                <span className="layer-group-title">{group.title}</span>
                {group.structures.map((structure) => (
                  <label key={structure.label}>
                    <input
                      type="checkbox"
                      checked={layers.visible[structure.label]}
                      onChange={(event) => updateLayers({
                        ...layers,
                        visible: { ...layers.visible, [structure.label]: event.currentTarget.checked },
                      })}
                    />
                    <span className="layer-swatch" style={{ background: structure.color }} />
                    <span><strong>{structure.long}</strong><small>{structure.short}</small></span>
                    <em className={structure.status === "À VÉRIFIER" ? "warn" : ""}>{structure.status}</em>
                  </label>
                ))}
              </div>
            ))}
          </div>
          {!overlaysAvailable && (
            <p className="rail-copy">Aucun overlay n’est affiché, car ce cas ne possède pas de résultat de segmentation.</p>
          )}
          <div className="layer-filters" aria-label="Filtres des couches">
            <button type="button" onClick={() => applyFilter(ALL_LABELS)}>Toutes</button>
            <button type="button" onClick={() => applyFilter([1, 2, 3, 4])}>Priors</button>
            <button type="button" onClick={() => applyFilter([5, 6, 7, 8])}>Spécifiques</button>
            <button type="button" onClick={() => applyFilter([1, 2, 5, 6])}>Gauche</button>
            <button type="button" onClick={() => applyFilter([3, 4, 7, 8])}>Droite</button>
          </div>
          <label className="layer-opacity">
            <span>Priors de localisation <strong>{Math.round(layers.totalSegOpacity * 100)}%</strong></span>
            <input
              aria-label="Opacité des overlays TotalSegmentator"
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={layers.totalSegOpacity}
              onChange={(event) => updateLayers({
                ...layers,
                totalSegOpacity: Number(event.currentTarget.value),
              })}
            />
          </label>
          <label className="layer-opacity second-model-opacity">
            <span>Opacité segmentation carotidienne <strong>{Math.round(layers.secondModelOpacity * 100)}%</strong></span>
            <input
              aria-label="Opacité des overlays CarotidAnalyzer"
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={layers.secondModelOpacity}
              onChange={(event) => updateLayers({
                ...layers,
                secondModelOpacity: Number(event.currentTarget.value),
              })}
            />
          </label>
        </aside>}
      </div>
    </section>
  );
}
