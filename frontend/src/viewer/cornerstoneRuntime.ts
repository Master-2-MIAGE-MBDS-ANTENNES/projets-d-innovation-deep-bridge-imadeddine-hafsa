import {
  Enums as CoreEnums,
  RenderingEngine,
  cache,
  eventTarget,
  imageLoader,
  init as initCornerstone,
  setVolumesForViewports,
  volumeLoader,
} from "@cornerstonejs/core";
import {
  CrosshairsTool,
  Enums as ToolEnums,
  PanTool,
  ScaleOverlayTool,
  StackScrollTool,
  ToolGroupManager,
  TrackballRotateTool,
  WindowLevelTool,
  ZoomTool,
  addTool,
  init as initTools,
  segmentation,
} from "@cornerstonejs/tools";
import {
  cornerstoneNiftiImageLoader,
  createNiftiImageIdsAndCacheMetadata,
  init as initNifti,
} from "@cornerstonejs/nifti-volume-loader";
import type { CaseImagingManifest } from "../types";

export type ViewerTool = "WindowLevel" | "Pan" | "Zoom" | "Crosshairs";

export interface LayerState {
  visible: Record<number, boolean>;
  totalSegOpacity: number;
  secondModelOpacity: number;
}

export interface ViewerElements {
  axial: HTMLDivElement;
  coronal: HTMLDivElement;
  sagittal: HTMLDivElement;
  volume3d: HTMLDivElement;
}

export interface CornerstoneViewerHandle {
  setPrimaryTool(tool: ViewerTool): void;
  updateLayers(state: LayerState): void;
  reset(): void;
  focusWorld(worldRasMm: [number, number, number]): void;
  resize(): void;
  destroy(): void;
}

const TOTAL_SEG_COLOR_LUT: [number, number, number, number][] = [
  [0, 0, 0, 0],
  [41, 199, 239, 255],
  [120, 116, 251, 255],
  [250, 163, 52, 255],
  [237, 79, 122, 255],
];

const SECOND_MODEL_COLOR_LUT: [number, number, number, number][] = [
  [0, 0, 0, 0],
  [35, 220, 233, 255],
  [255, 210, 74, 255],
  [255, 128, 55, 255],
  [244, 83, 157, 255],
];

let initialization: Promise<void> | null = null;

async function ensureInitialized(): Promise<void> {
  if (!initialization) {
    initialization = (async () => {
      await initCornerstone();
      initTools();
      initNifti();
      imageLoader.registerImageLoader("nifti", cornerstoneNiftiImageLoader);
      [
        WindowLevelTool,
        PanTool,
        ZoomTool,
        StackScrollTool,
        CrosshairsTool,
        ScaleOverlayTool,
        TrackballRotateTool,
      ].forEach((tool) => addTool(tool));
    })();
  }
  return initialization;
}

interface VolumeLoadProgress {
  success: boolean;
  framesProcessed: number;
  totalNumFrames: number;
  error?: unknown;
}

async function loadVolume(
  volumeId: string,
  imageIds: string[],
  waitForCompletion = false,
) {
  const volume = await volumeLoader.createAndCacheVolume(volumeId, { imageIds });
  if (!waitForCompletion) {
    volume.load();
    return volume;
  }
  await new Promise<void>((resolve, reject) => {
    volume.load((rawProgress) => {
      const progress = rawProgress as VolumeLoadProgress;
      if (!progress.success) {
        reject(progress.error ?? new Error(`Impossible de charger ${volumeId}`));
        return;
      }
      if (progress.framesProcessed === progress.totalNumFrames) resolve();
    });
  });
  return volume;
}

export async function createCornerstoneViewer(
  manifest: CaseImagingManifest,
  elements: ViewerElements,
  initialLayers: LayerState,
  onProgress: (message: string) => void,
): Promise<CornerstoneViewerHandle> {
  await ensureInitialized();
  const suffix = crypto.randomUUID();
  const engineId = `deepbridge-engine-${suffix}`;
  const mprGroupId = `deepbridge-mpr-${suffix}`;
  const volumeGroupId = `deepbridge-volume-${suffix}`;
  const viewportIds = {
    axial: `axial-${suffix}`,
    coronal: `coronal-${suffix}`,
    sagittal: `sagittal-${suffix}`,
    volume3d: `volume3d-${suffix}`,
  };
  const mprIds = [viewportIds.axial, viewportIds.coronal, viewportIds.sagittal];
  const allIds = [...mprIds, viewportIds.volume3d];
  const engine = new RenderingEngine(engineId);
  engine.enableElement({
    viewportId: viewportIds.axial,
    type: CoreEnums.ViewportType.ORTHOGRAPHIC,
    element: elements.axial,
    defaultOptions: { orientation: CoreEnums.OrientationAxis.AXIAL },
  });
  engine.enableElement({
    viewportId: viewportIds.coronal,
    type: CoreEnums.ViewportType.ORTHOGRAPHIC,
    element: elements.coronal,
    defaultOptions: { orientation: CoreEnums.OrientationAxis.CORONAL },
  });
  engine.enableElement({
    viewportId: viewportIds.sagittal,
    type: CoreEnums.ViewportType.ORTHOGRAPHIC,
    element: elements.sagittal,
    defaultOptions: { orientation: CoreEnums.OrientationAxis.SAGITTAL },
  });
  engine.enableElement({
    viewportId: viewportIds.volume3d,
    type: CoreEnums.ViewportType.VOLUME_3D,
    element: elements.volume3d,
  });

  onProgress("Lecture des métadonnées NIfTI vérifiées…");
  const sourceUrl = new URL(manifest.viewer_source.content_url, window.location.href).href;
  const [sourceImageIds, totalSegImageIds, secondModelImageIds] = await Promise.all([
    createNiftiImageIdsAndCacheMetadata({ url: sourceUrl }),
    manifest.viewer_labelmap
      ? createNiftiImageIdsAndCacheMetadata({
          url: new URL(manifest.viewer_labelmap.content_url, window.location.href).href,
        })
      : Promise.resolve(null),
    manifest.second_model_labelmap
      ? createNiftiImageIdsAndCacheMetadata({
          url: new URL(manifest.second_model_labelmap.content_url, window.location.href).href,
        })
      : Promise.resolve(null),
  ]);
  // Volume cache keys must be viewer-instance scoped. React StrictMode may
  // briefly overlap a cancelled setup with its replacement; checksum-only
  // keys let the cancelled viewer evict the live viewer's volume.
  const sourceVolumeId = `cornerstoneStreamingImageVolume:source-${manifest.viewer_source.sha256}-${suffix}`;
  const totalSegVolumeId = manifest.viewer_labelmap
    ? `cornerstoneStreamingImageVolume:totalseg-${manifest.viewer_labelmap.sha256}-${suffix}`
    : null;
  const secondModelVolumeId = manifest.second_model_labelmap
    ? `cornerstoneStreamingImageVolume:carotid-specific-${manifest.second_model_labelmap.sha256}-${suffix}`
    : null;
  const totalSegmentationId = `verified-totalseg-${suffix}`;
  const secondModelSegmentationId = `verified-carotid-specific-${suffix}`;

  onProgress("Chargement de la CTA locale vérifiée et des preuves propres au cas…");
  await Promise.all([
    // The source is a streaming volume: waiting for every frame before it is
    // attached to a viewport can deadlock large CTA-only volumes. Instance-
    // scoped cache keys below keep the asynchronous load isolated and safe.
    loadVolume(sourceVolumeId, sourceImageIds),
    totalSegVolumeId && totalSegImageIds
      ? loadVolume(totalSegVolumeId, totalSegImageIds, true)
      : Promise.resolve(),
    secondModelVolumeId && secondModelImageIds
      ? loadVolume(secondModelVolumeId, secondModelImageIds, true)
      : Promise.resolve(),
  ]);
  await setVolumesForViewports(engine, [{ volumeId: sourceVolumeId }], mprIds);

  const segmentationDefinitions: Parameters<typeof segmentation.addSegmentations>[0] = [];
  if (totalSegVolumeId) {
    segmentationDefinitions.push({
      segmentationId: totalSegmentationId,
      representation: {
        type: ToolEnums.SegmentationRepresentations.Labelmap,
        data: { volumeId: totalSegVolumeId },
      },
      config: {
        label: "Priors de localisation TotalSegmentator vérifiés",
        segments: {
          1: { label: "ACC gauche", active: true, locked: true },
          2: { label: "ACI gauche", active: true, locked: true },
          3: { label: "ACC droite", active: true, locked: true },
          4: { label: "ACI droite", active: true, locked: true },
        },
      },
    });
  }
  if (secondModelVolumeId) {
    segmentationDefinitions.push({
      segmentationId: secondModelSegmentationId,
      representation: {
        type: ToolEnums.SegmentationRepresentations.Labelmap,
        data: { volumeId: secondModelVolumeId },
      },
      config: {
        label: "Masques lumen et plaque CarotidAnalyzer vérifiés",
        segments: {
          1: { label: "Lumen gauche", active: true, locked: true },
          2: { label: "Plaque gauche", active: true, locked: true },
          3: { label: "Lumen droit", active: true, locked: true },
          4: { label: "Plaque droite", active: true, locked: true },
        },
      },
    });
  }
  if (segmentationDefinitions.length) segmentation.addSegmentations(segmentationDefinitions);
  mprIds.forEach((viewportId) => {
    const representations: Parameters<
      typeof segmentation.addSegmentationRepresentations
    >[1] = [];
    if (totalSegVolumeId) representations.push({
        segmentationId: totalSegmentationId,
        type: ToolEnums.SegmentationRepresentations.Labelmap,
        config: { colorLUTOrIndex: TOTAL_SEG_COLOR_LUT, useSliceRendering: true },
      });
    if (secondModelVolumeId) representations.push({
        segmentationId: secondModelSegmentationId,
        type: ToolEnums.SegmentationRepresentations.Labelmap,
        config: { colorLUTOrIndex: SECOND_MODEL_COLOR_LUT, useSliceRendering: true },
      });
    if (representations.length) {
      segmentation.addSegmentationRepresentations(viewportId, representations);
    }
  });
  if (secondModelVolumeId) segmentation.addSegmentationRepresentations(viewportIds.volume3d, [{
      segmentationId: secondModelSegmentationId,
      type: ToolEnums.SegmentationRepresentations.Labelmap,
      config: { colorLUTOrIndex: SECOND_MODEL_COLOR_LUT, useSliceRendering: false },
    },
  ]);

  const volumeRepresentationReady = new Promise<void>((resolve) => {
    const onRendered = (event: Event) => {
      const detail = (event as CustomEvent<{ viewportId?: string }>).detail;
      if (detail?.viewportId !== viewportIds.volume3d) return;
      eventTarget.removeEventListener(ToolEnums.Events.SEGMENTATION_RENDERED, onRendered);
      resolve();
    };
    eventTarget.addEventListener(ToolEnums.Events.SEGMENTATION_RENDERED, onRendered);
    window.setTimeout(() => {
      eventTarget.removeEventListener(ToolEnums.Events.SEGMENTATION_RENDERED, onRendered);
      resolve();
    }, 2_000);
  });

  const applyStyle = (segmentationId: string, opacity: number) => {
    segmentation.config.style.setStyle(
      { segmentationId, type: ToolEnums.SegmentationRepresentations.Labelmap },
      {
        renderFill: true,
        renderFillInactive: true,
        fillAlpha: opacity,
        fillAlphaInactive: opacity,
        renderOutline: true,
        renderOutlineInactive: true,
        outlineWidth: 1,
        outlineWidthInactive: 1,
        outlineOpacity: 1,
        outlineOpacityInactive: 1,
      },
    );
  };

  const applyLayerState = (state: LayerState) => {
    if (totalSegVolumeId) applyStyle(totalSegmentationId, state.totalSegOpacity);
    if (secondModelVolumeId) applyStyle(secondModelSegmentationId, state.secondModelOpacity);
    if (totalSegVolumeId) mprIds.forEach((viewportId) => {
      for (const label of [1, 2, 3, 4]) {
        segmentation.config.visibility.setSegmentIndexVisibility(
          viewportId,
          { segmentationId: totalSegmentationId, type: ToolEnums.SegmentationRepresentations.Labelmap },
          label,
          state.visible[label],
        );
      }
    });
    if (secondModelVolumeId) allIds.forEach((viewportId) => {
      for (const label of [1, 2, 3, 4]) {
        segmentation.config.visibility.setSegmentIndexVisibility(
          viewportId,
          { segmentationId: secondModelSegmentationId, type: ToolEnums.SegmentationRepresentations.Labelmap },
          label,
          state.visible[label + 4],
        );
      }
    });
  };
  applyLayerState(initialLayers);
  mprIds.forEach((viewportId) => {
    const viewport = engine.getViewport(viewportId) as {
      setProperties: (properties: { voiRange: { lower: number; upper: number } }, volumeId?: string) => void;
    };
    viewport.setProperties({ voiRange: { lower: -150, upper: 800 } }, sourceVolumeId);
  });

  const mprGroup = ToolGroupManager.createToolGroup(mprGroupId);
  if (!mprGroup) throw new Error("Impossible de créer le groupe d’outils MPR");
  [
    WindowLevelTool.toolName,
    PanTool.toolName,
    ZoomTool.toolName,
    StackScrollTool.toolName,
    CrosshairsTool.toolName,
    ScaleOverlayTool.toolName,
  ].forEach((toolName) => mprGroup.addTool(toolName));
  mprIds.forEach((viewportId) => mprGroup.addViewport(viewportId, engineId));
  mprGroup.setToolActive(WindowLevelTool.toolName, {
    bindings: [{ mouseButton: ToolEnums.MouseBindings.Primary }],
  });
  mprGroup.setToolActive(PanTool.toolName, {
    bindings: [{ mouseButton: ToolEnums.MouseBindings.Auxiliary }],
  });
  mprGroup.setToolActive(ZoomTool.toolName, {
    bindings: [{ mouseButton: ToolEnums.MouseBindings.Secondary }],
  });
  mprGroup.setToolActive(StackScrollTool.toolName, {
    bindings: [{ mouseButton: ToolEnums.MouseBindings.Wheel }],
  });
  mprGroup.setToolEnabled(ScaleOverlayTool.toolName);

  const volumeGroup = ToolGroupManager.createToolGroup(volumeGroupId);
  if (!volumeGroup) throw new Error("Impossible de créer le groupe d’outils 3D");
  [TrackballRotateTool.toolName, PanTool.toolName, ZoomTool.toolName].forEach(
    (toolName) => volumeGroup.addTool(toolName),
  );
  volumeGroup.addViewport(viewportIds.volume3d, engineId);
  volumeGroup.setToolActive(TrackballRotateTool.toolName, {
    bindings: [{ mouseButton: ToolEnums.MouseBindings.Primary }],
  });
  volumeGroup.setToolActive(PanTool.toolName, {
    bindings: [{ mouseButton: ToolEnums.MouseBindings.Auxiliary }],
  });
  volumeGroup.setToolActive(ZoomTool.toolName, {
    bindings: [{ mouseButton: ToolEnums.MouseBindings.Secondary }],
  });

  engine.resize(true, false);
  allIds.forEach((id) => engine.getViewport(id).resetCamera());
  const bounds = manifest.second_model_labelmap?.visualization_bounds_ras_mm
    ?? manifest.viewer_labelmap?.visualization_bounds_ras_mm
    ?? null;
  const frameVolume3d = () => {
    const viewport = engine.getViewport(viewportIds.volume3d);
    viewport.resetCamera();
    const renderer = viewport.getRenderer();
    const camera = renderer.getActiveCamera();
    camera.azimuth(35);
    camera.elevation(70);
    camera.orthogonalizeViewUp();
    renderer.resetCameraClippingRange();
  };
  if (bounds) {
    const center: [number, number, number] = [
      (bounds[0] + bounds[1]) / 2,
      (bounds[2] + bounds[3]) / 2,
      (bounds[4] + bounds[5]) / 2,
    ];
    mprIds.forEach((id) => {
      const viewport = engine.getViewport(id);
      const camera = viewport.getCamera();
      if (!camera.focalPoint || !camera.position) return;
      const delta: [number, number, number] = [
        center[0] - camera.focalPoint[0],
        center[1] - camera.focalPoint[1],
        center[2] - camera.focalPoint[2],
      ];
      viewport.setCamera({
        focalPoint: center,
        position: [
          camera.position[0] + delta[0],
          camera.position[1] + delta[1],
          camera.position[2] + delta[2],
        ],
      });
    });
    await volumeRepresentationReady;
    frameVolume3d();
  }
  engine.renderViewports(allIds);
  onProgress(
    manifest.segmentations.length
      ? "Prêt — CTA locale et overlays vérifiés propres au cas disponibles."
      : "Prêt — CTA locale seule ; aucune segmentation n’a été produite pour ce cas.",
  );

  const primaryTools: Record<ViewerTool, string> = {
    WindowLevel: WindowLevelTool.toolName,
    Pan: PanTool.toolName,
    Zoom: ZoomTool.toolName,
    Crosshairs: CrosshairsTool.toolName,
  };

  return {
    setPrimaryTool(tool) {
      Object.values(primaryTools).forEach((toolName) => {
        if (mprGroup.getToolInstance(toolName)) {
          mprGroup.setToolPassive(toolName, { removeAllBindings: true });
        }
      });
      mprGroup.setToolActive(primaryTools[tool], {
        bindings: [{ mouseButton: ToolEnums.MouseBindings.Primary }],
      });
    },
    updateLayers(next) {
      applyLayerState(next);
      engine.renderViewports(allIds);
    },
    reset() {
      mprIds.forEach((id) => {
        const viewport = engine.getViewport(id);
        viewport.resetCamera();
        if ("resetProperties" in viewport) {
          (viewport as { resetProperties: (volumeId?: string) => void }).resetProperties(sourceVolumeId);
        }
      });
      frameVolume3d();
      engine.renderViewports(allIds);
    },
    focusWorld(worldRasMm) {
      mprIds.forEach((id) => {
        const viewport = engine.getViewport(id);
        const camera = viewport.getCamera();
        if (!camera.focalPoint || !camera.position) return;
        const delta: [number, number, number] = [
          worldRasMm[0] - camera.focalPoint[0],
          worldRasMm[1] - camera.focalPoint[1],
          worldRasMm[2] - camera.focalPoint[2],
        ];
        viewport.setCamera({
          focalPoint: worldRasMm,
          position: [
            camera.position[0] + delta[0],
            camera.position[1] + delta[1],
            camera.position[2] + delta[2],
          ],
        });
      });
      engine.renderViewports(mprIds);
    },
    resize() {
      engine.resize(true, true);
    },
    destroy() {
      if (totalSegVolumeId) segmentation.removeSegmentation(totalSegmentationId);
      if (secondModelVolumeId) segmentation.removeSegmentation(secondModelSegmentationId);
      ToolGroupManager.destroyToolGroup(mprGroupId);
      ToolGroupManager.destroyToolGroup(volumeGroupId);
      engine.destroy();
      cache.removeVolumeLoadObject(sourceVolumeId);
      if (totalSegVolumeId) cache.removeVolumeLoadObject(totalSegVolumeId);
      if (secondModelVolumeId) cache.removeVolumeLoadObject(secondModelVolumeId);
    },
  };
}
