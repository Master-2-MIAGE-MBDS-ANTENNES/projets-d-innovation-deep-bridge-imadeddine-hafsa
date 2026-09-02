import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ChartNoAxesCombined, CircleAlert, Eye, EyeOff, RotateCcw } from "lucide-react";
import { api } from "../api";
import { libelleCote } from "../formatters";
import type { GeometryEvidenceManifest, Side } from "../types";
import { DiameterProfile } from "./DiameterProfile";

type VtkActor = {
  setMapper: (mapper: unknown) => void;
  setVisibility: (value: boolean) => void;
  getProperty: () => {
    setColor: (red: number, green: number, blue: number) => void;
    setOpacity: (value: number) => void;
    setLineWidth: (value: number) => void;
  };
};

type VtkWindow = {
  getRenderer: () => {
    addActor: (actor: VtkActor) => void;
    resetCamera: () => void;
    resetCameraClippingRange: () => void;
    getActiveCamera: () => { zoom: (factor: number) => void };
  };
  getRenderWindow: () => { render: () => void };
  setContainer: (element: HTMLDivElement) => void;
  resize: () => void;
  delete: () => void;
};

const COLORS: Record<Side, [number, number, number]> = {
  left: [0.12, 0.78, 0.9],
  right: [1, 0.43, 0.16],
};

export function GeometryViewport({
  geometry,
  expanded,
  onSelectWorld,
}: {
  geometry: GeometryEvidenceManifest;
  expanded: boolean;
  onSelectWorld: (worldRasMm: [number, number, number]) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<{
    generic: VtkWindow;
    surfaces: Partial<Record<Side, VtkActor>>;
    centerlines: Partial<Record<Side, VtkActor>>;
  } | null>(null);
  const [visible, setVisible] = useState<Record<Side, boolean>>({ left: true, right: true });
  const [profileSide, setProfileSide] = useState<Side>("left");
  const [profileOpen, setProfileOpen] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const profileQuery = useQuery({
    queryKey: ["geometry-profile", geometry.case_uid, profileSide],
    queryFn: () => api.geometryProfile(geometry.case_uid, profileSide),
    enabled: profileOpen,
    staleTime: Number.POSITIVE_INFINITY,
  });

  useEffect(() => {
    if (!host.current) return;
    let disposed = false;
    let resizeObserver: ResizeObserver | null = null;
    setLoaded(false);
    setError(null);
    Promise.all([
      import("@kitware/vtk.js/Rendering/Profiles/Geometry"),
      import("@kitware/vtk.js/Rendering/Misc/GenericRenderWindow"),
      import("@kitware/vtk.js/IO/XML/XMLPolyDataReader"),
      import("@kitware/vtk.js/Filters/Core/CleanPolyData"),
      import("@kitware/vtk.js/Filters/General/TubeFilter"),
      import("@kitware/vtk.js/Rendering/Core/Mapper"),
      import("@kitware/vtk.js/Rendering/Core/Actor"),
    ]).then(async ([, genericModule, readerModule, cleanModule, tubeModule, mapperModule, actorModule]) => {
      if (disposed || !host.current) return;
      const generic = genericModule.default.newInstance({ background: [0.012, 0.03, 0.055] }) as unknown as VtkWindow;
      generic.setContainer(host.current);
      generic.resize();
      const surfaces: Partial<Record<Side, VtkActor>> = {};
      const centerlines: Partial<Record<Side, VtkActor>> = {};
      await Promise.all(geometry.surfaces.map(async (surface) => {
        const reader = readerModule.default.newInstance();
        const mapper = mapperModule.default.newInstance();
        const actor = actorModule.default.newInstance() as unknown as VtkActor;
        mapper.setInputConnection(reader.getOutputPort());
        actor.setMapper(mapper);
        actor.getProperty().setColor(...COLORS[surface.side]);
        actor.getProperty().setOpacity(0.34);
        actor.setVisibility(visible[surface.side]);
        generic.getRenderer().addActor(actor);
        await reader.setUrl(surface.content_url);
        surfaces[surface.side] = actor;
      }));
      await Promise.all(geometry.centerlines.map(async (centerline) => {
        const reader = readerModule.default.newInstance();
        const clean = cleanModule.default.newInstance({
          pointMerging: true,
          toleranceIsAbsolute: true,
          absoluteTolerance: 0.00001,
          convertLinesToPoints: false,
        });
        const tube = tubeModule.default.newInstance({
          radius: 0.5,
          numberOfSides: 12,
          capping: true,
        });
        const mapper = mapperModule.default.newInstance();
        const actor = actorModule.default.newInstance() as unknown as VtkActor;
        clean.setInputConnection(reader.getOutputPort());
        tube.setInputConnection(clean.getOutputPort());
        mapper.setInputConnection(tube.getOutputPort());
        actor.setMapper(mapper);
        const lineColor: [number, number, number] = (
          centerline.side === "left"
            ? [0.78, 0.98, 1]
            : [1, 0.92, 0.28]
        );
        actor.getProperty().setColor(...lineColor);
        actor.getProperty().setOpacity(1);
        actor.getProperty().setLineWidth(6);
        actor.setVisibility(visible[centerline.side]);
        generic.getRenderer().addActor(actor);
        await reader.setUrl(centerline.content_url);
        centerlines[centerline.side] = actor;
      }));
      if (disposed) {
        generic.delete();
        return;
      }
      const renderer = generic.getRenderer();
      renderer.resetCamera();
      renderer.getActiveCamera().zoom(1.22);
      renderer.resetCameraClippingRange();
      generic.getRenderWindow().render();
      scene.current = { generic, surfaces, centerlines };
      resizeObserver = new ResizeObserver(() => {
        generic.resize();
        renderer.resetCameraClippingRange();
        generic.getRenderWindow().render();
      });
      resizeObserver.observe(host.current);
      setLoaded(true);
    }).catch((reason: unknown) => {
      if (!disposed) {
        setError(reason instanceof Error ? reason.message : "erreur vtk.js inconnue");
      }
    });
    return () => {
      disposed = true;
      resizeObserver?.disconnect();
      scene.current?.generic.delete();
      scene.current = null;
    };
  }, [geometry]);

  useEffect(() => {
    if (!loaded || !scene.current) return;
    const generic = scene.current.generic;
    const renderer = generic.getRenderer();
    const frame = window.requestAnimationFrame(() => {
      generic.resize();
      renderer.resetCamera();
      renderer.getActiveCamera().zoom(expanded ? 2.05 : 1.22);
      renderer.resetCameraClippingRange();
      generic.getRenderWindow().render();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [expanded, loaded]);

  const toggleSide = (side: Side) => {
    const next = !visible[side];
    setVisible((current) => ({ ...current, [side]: next }));
    scene.current?.surfaces[side]?.setVisibility(next);
    scene.current?.centerlines[side]?.setVisibility(next);
    scene.current?.generic.getRenderWindow().render();
  };

  const reset = () => {
    const generic = scene.current?.generic;
    if (!generic) return;
    const renderer = generic.getRenderer();
    renderer.resetCamera();
    renderer.getActiveCamera().zoom(1.22);
    renderer.resetCameraClippingRange();
    generic.getRenderWindow().render();
  };

  return (
    <div className="geometry-vtk-layer" aria-label="Surfaces carotidiennes réelles et centerlines validées">
      <div className="vtk-host" ref={host} />
      <div className="geometry-legend">
        {(["left", "right"] as const).map((side) => {
          const evidence = geometry.sides.find((item) => item.side === side);
          return (
            <button type="button" key={side} disabled={!loaded} onClick={() => toggleSide(side)}>
              {visible[side] ? <Eye size={11} /> : <EyeOff size={11} />}
              <span className={`surface-dot ${side}`} />
              <strong>{libelleCote(side)}</strong>
              <small>surface + axe · {evidence?.centerline_length_mm?.toFixed(1)} mm</small>
            </button>
          );
        })}
        <button className="geometry-action" type="button" disabled={!loaded} onClick={reset} aria-label="Réinitialiser la caméra des surfaces"><RotateCcw size={12} /> Réinitialiser</button>
        <button
          type="button"
          className={`geometry-action ${profileOpen ? "active" : ""}`}
          aria-expanded={profileOpen}
          onClick={() => setProfileOpen((open) => !open)}
        >
          <ChartNoAxesCombined size={12} /> {profileOpen ? "Masquer le profil" : "Afficher le profil"}
        </button>
      </div>
      <div className="geometry-status-badge">Surfaces et axes validés</div>
      {profileOpen && <div className="profile-side-switch" aria-label="Côté du profil de diamètre">
        {(["left", "right"] as const).map((side) => (
          <button
            type="button"
            className={profileSide === side ? "active" : ""}
            onClick={() => setProfileSide(side)}
            key={side}
          >{libelleCote(side)}</button>
        ))}
      </div>}
      {profileOpen && profileQuery.data && (
        <DiameterProfile
          key={`${geometry.case_uid}-${profileSide}`}
          profile={profileQuery.data}
          onSelectWorld={onSelectWorld}
        />
      )}
      {profileOpen && profileQuery.error && (
        <div className="profile-error"><CircleAlert size={10} /> Profil réel indisponible</div>
      )}
      {!loaded && !error && <div className="surface-loading">Chargement de la géométrie 3D…</div>}
      {error && <div className="surface-loading error" role="alert">Impossible de charger les surfaces. Vérifiez les fichiers géométriques de cet examen.</div>}
    </div>
  );
}
