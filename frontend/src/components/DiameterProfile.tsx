import { useMemo, useState } from "react";
import { libelleCote } from "../formatters";
import type { GeometryProfileResponse } from "../types";

const WIDTH = 440;
const HEIGHT = 126;
const PAD = { left: 32, right: 12, top: 12, bottom: 24 };

function pathFor(
  values: Array<{ x: number; y: number | null }>,
  xScale: (value: number) => number,
  yScale: (value: number) => number,
): string {
  let path = "";
  let open = false;
  values.forEach(({ x, y }) => {
    if (y === null || !Number.isFinite(y)) {
      open = false;
      return;
    }
    path += `${open ? "L" : "M"}${xScale(x).toFixed(2)},${yScale(y).toFixed(2)} `;
    open = true;
  });
  return path.trim();
}

export function DiameterProfile({
  profile,
  onSelectWorld,
}: {
  profile: GeometryProfileResponse;
  onSelectWorld: (world: [number, number, number]) => void;
}) {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const plot = useMemo(() => {
    const points = profile.points;
    const xMax = Math.max(...points.map((point) => point.arclength_mm), 1);
    const diameters = points.flatMap((point) =>
      [point.mis_diameter_mm, point.equivalent_diameter_mm].filter(
        (value): value is number => value !== null && Number.isFinite(value),
      ),
    );
    const yMax = Math.max(...diameters, 1) * 1.08;
    const xScale = (value: number) =>
      PAD.left + (value / xMax) * (WIDTH - PAD.left - PAD.right);
    const yScale = (value: number) =>
      HEIGHT - PAD.bottom - (value / yMax) * (HEIGHT - PAD.top - PAD.bottom);
    const nearestWorldIndex = (world: [number, number, number] | null) => {
      if (!world || points.length === 0) return null;
      return points.reduce((best, point, index) => {
        const distance = Math.hypot(point.ras_x_mm - world[0], point.ras_y_mm - world[1], point.ras_z_mm - world[2]);
        const bestPoint = points[best];
        const bestDistance = Math.hypot(bestPoint.ras_x_mm - world[0], bestPoint.ras_y_mm - world[1], bestPoint.ras_z_mm - world[2]);
        return distance < bestDistance ? index : best;
      }, 0);
    };
    const dminIndex = nearestWorldIndex(profile.nascet.dmin_world_ras_mm);
    const referenceStartIndex = nearestWorldIndex(profile.nascet.reference_segment_world_ras_mm?.start ?? null);
    const referenceEndIndex = nearestWorldIndex(profile.nascet.reference_segment_world_ras_mm?.end ?? null);
    return {
      xMax,
      yMax,
      xScale,
      yScale,
      misPath: pathFor(
        points.map((point) => ({ x: point.arclength_mm, y: point.mis_diameter_mm })),
        xScale,
        yScale,
      ),
      sectionPath: pathFor(
        points.map((point) => ({
          x: point.arclength_mm,
          y: point.section_valid ? point.equivalent_diameter_mm : null,
        })),
        xScale,
        yScale,
      ),
      dminIndex,
      referenceStartIndex,
      referenceEndIndex,
    };
  }, [profile]);
  const selected = selectedIndex === null ? null : profile.points[selectedIndex];

  const selectNearest = (clientX: number, clientY: number, target: SVGSVGElement): number | null => {
    const transform = target.getScreenCTM();
    if (!transform || profile.points.length === 0) return null;
    const pointer = target.createSVGPoint();
    pointer.x = clientX;
    pointer.y = clientY;
    const local = pointer.matrixTransform(transform.inverse());
    // Map the pointer to the plotted axis, not the entire SVG or its letterbox.
    const normalized = Math.min(1, Math.max(0, (local.x - PAD.left) / (WIDTH - PAD.left - PAD.right)));
    const desired = normalized * plot.xMax;
    let nearest = 0;
    profile.points.forEach((point, index) => {
      if (
        Math.abs(point.arclength_mm - desired)
        < Math.abs(profile.points[nearest].arclength_mm - desired)
      ) nearest = index;
    });
    setSelectedIndex(nearest);
    return nearest;
  };

  return (
    <div className="diameter-profile" aria-label={`Profil de diamètre réel du côté ${libelleCote(profile.side).toLowerCase()}`}>
      <div className="profile-heading">
        <strong>{libelleCote(profile.side)} · profil de diamètre physique</strong>
        <span>Diamètre MIS</span><span>Diamètre de section orthogonale</span>
      </div>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label="Diamètre en millimètres selon l’abscisse curviligne de la centerline"
        onPointerMove={(event) => selectNearest(event.clientX, event.clientY, event.currentTarget)}
        onPointerDown={(event) => {
          const nearest = selectNearest(event.clientX, event.clientY, event.currentTarget);
          if (nearest === null) return;
          const point = profile.points[nearest];
          onSelectWorld([point.ras_x_mm, point.ras_y_mm, point.ras_z_mm]);
        }}
      >
        <line className="profile-axis" x1={PAD.left} y1={HEIGHT - PAD.bottom} x2={WIDTH - PAD.right} y2={HEIGHT - PAD.bottom} />
        <line className="profile-axis" x1={PAD.left} y1={PAD.top} x2={PAD.left} y2={HEIGHT - PAD.bottom} />
        <text x={4} y={PAD.top + 4}>{plot.yMax.toFixed(1)} mm</text>
        <text x={PAD.left} y={HEIGHT - 6}>0</text>
        <text x={WIDTH - PAD.right} y={HEIGHT - 6} textAnchor="end">{plot.xMax.toFixed(1)} mm</text>
        {plot.referenceStartIndex !== null && plot.referenceEndIndex !== null && profile.nascet.d_reference_lower_mm !== null && profile.nascet.d_reference_upper_mm !== null && (
          <rect
            className="profile-reference-band"
            x={plot.xScale(profile.points[plot.referenceStartIndex].arclength_mm)}
            width={Math.max(2, plot.xScale(profile.points[plot.referenceEndIndex].arclength_mm) - plot.xScale(profile.points[plot.referenceStartIndex].arclength_mm))}
            y={plot.yScale(profile.nascet.d_reference_upper_mm)}
            height={Math.max(1, plot.yScale(profile.nascet.d_reference_lower_mm) - plot.yScale(profile.nascet.d_reference_upper_mm))}
          />
        )}
        <path className="profile-mis" d={plot.misPath} />
        <path className="profile-section" d={plot.sectionPath} />
        {profile.points.filter((point) => point.plaque_adjacent).map((point) => (
          <circle
            className="profile-plaque"
            cx={plot.xScale(point.arclength_mm)}
            cy={plot.yScale(point.mis_diameter_mm)}
            r={1.5}
            key={point.index}
          />
        ))}
        {selected && (
          <>
            <line className="profile-cursor" x1={plot.xScale(selected.arclength_mm)} y1={PAD.top} x2={plot.xScale(selected.arclength_mm)} y2={HEIGHT - PAD.bottom} />
            <circle className="profile-cursor-point" cx={plot.xScale(selected.arclength_mm)} cy={plot.yScale(selected.mis_diameter_mm)} r={3} />
          </>
        )}
        {plot.dminIndex !== null && profile.nascet.d_min_mm !== null && (
          <>
            <line className="profile-dmin-line" x1={plot.xScale(profile.points[plot.dminIndex].arclength_mm)} y1={PAD.top} x2={plot.xScale(profile.points[plot.dminIndex].arclength_mm)} y2={HEIGHT - PAD.bottom} />
            <circle className="profile-dmin-point" cx={plot.xScale(profile.points[plot.dminIndex].arclength_mm)} cy={plot.yScale(profile.nascet.d_min_mm)} r={3.5} />
            <text className="profile-marker-label" x={plot.xScale(profile.points[plot.dminIndex].arclength_mm) + 4} y={PAD.top + 8}>Dmin</text>
          </>
        )}
      </svg>
      <div className="profile-readout">
        {selected ? (
          <>
            <span>s {selected.arclength_mm.toFixed(2)} mm</span>
            <span>MIS Ø {selected.mis_diameter_mm.toFixed(2)} mm</span>
            <span>Section Ø {selected.equivalent_diameter_mm?.toFixed(2) ?? "invalide"} mm</span>
            <button
              type="button"
              onClick={() => onSelectWorld([
                selected.ras_x_mm,
                selected.ras_y_mm,
                selected.ras_z_mm,
              ])}
            >Localiser dans la MPR</button>
          </>
        ) : (
          <span>Courbes physiques Python · zone bleue = référence distale et borne de mesure.</span>
        )}
        {profile.nascet.dmin_world_ras_mm && <button type="button" onClick={() => onSelectWorld(profile.nascet.dmin_world_ras_mm!)}>Localiser Dmin</button>}
        {profile.nascet.reference_segment_world_ras_mm?.start && <button type="button" onClick={() => onSelectWorld(profile.nascet.reference_segment_world_ras_mm!.start)}>Localiser Dref</button>}
      </div>
    </div>
  );
}
