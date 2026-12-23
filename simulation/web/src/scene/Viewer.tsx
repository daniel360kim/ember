import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode, type Ref } from "react";
import { Box3, Vector3, type Object3D } from "three";
import { cx, download, useLatest, useSize } from "../lib/dom";
import type { Playback } from "../playback/playback";
import { useSettings } from "../state/settings";
import { CameraIcon, EmptyState, FitIcon, IconButton, toast, WarningIcon } from "../ui";
import type { Vec3 } from "./frames";
import { disposeObject, SceneView, type FramePart, type Viewpoint } from "./SceneView";
import styles from "./scene.module.css";

const ViewContext = createContext<SceneView | null>(null);

/** The view a scene component is drawn in. Only for components inside a Viewer. */
export function useSceneView(): SceneView {
  const view = useContext(ViewContext);
  if (!view) throw new Error("scene components have to be placed inside a <Viewer>");
  return view;
}

/**
 * Adds an object to the scene for as long as the component is mounted. `create` runs again
 * when a dependency changes; the old object is removed and its GPU memory freed.
 */
export function useSceneObject<T extends Object3D>(create: (view: SceneView) => T, dependencies: readonly unknown[]): T | null {
  const view = useSceneView();
  const [object, setObject] = useState<T | null>(null);
  useLayoutEffect(() => {
    const made = create(view);
    view.scene.add(made);
    view.invalidate();
    setObject(made);
    return () => {
      view.scene.remove(made);
      made.traverse(disposeObject);
      view.invalidate();
      setObject(null);
    };
  }, [view, ...dependencies]);
  return object;
}

/** Runs before every frame. Reading a clock or the camera here moves things without rendering React. `part`: "camera" for what moves the camera itself. */
export function useSceneFrame(callback: (view: SceneView) => void, part?: FramePart): void {
  const view = useSceneView();
  const latest = useLatest(callback);
  useEffect(() => view.onFrame((v) => latest.current(v), part), [view, latest, part]);
  // The component rendered, so what the callback reads may have changed.
  useEffect(() => view.invalidate());
}

/** A box in world coordinates, and where to look at it from. */
export interface Framing {
  min: Vec3;
  max: Vec3;
  from?: Viewpoint;
  /** The camera goes there again when this changes, for example with the vehicle. */
  key?: string;
}

interface ViewerProps {
  /** Accessible description of what is shown. */
  label: string;
  /** What the camera shows at first, and after "Fit to view". */
  framing: Framing;
  /** Redraws whenever this clock moves. */
  playback?: Playback;
  /** Something to keep in view, with `camera` saying how. */
  subject?: () => Vec3 | null;
  /**
   * "orbit": the camera stays where the user puts it. "follow": it travels with the subject.
   * "track": it stands still and turns towards the subject, like someone at the launch site.
   */
  camera?: "orbit" | "follow" | "track";
  /** Buttons in the corner, before the standard ones. */
  tools?: ReactNode;
  /** Name of the image file made by the camera button. */
  imageName?: string;
  className?: string;
  ref?: Ref<SceneView>;
  /** Scene components, and ordinary elements that are laid over the picture. */
  children?: ReactNode;
}

const DEFAULT_FROM: Viewpoint = { azimuthDeg: 150, elevationDeg: 11 };

export function Viewer({ label, framing, playback, subject, camera = "orbit", tools, imageName = "ember", className, ref, children }: ViewerProps) {
  const host = useRef<HTMLDivElement>(null);
  const [view, setView] = useState<SceneView | null>(null);
  const [failed, setFailed] = useState(false);
  const size = useSize(host);
  const graphics = useSettings((s) => s.graphics);

  useLayoutEffect(() => {
    let made: SceneView;
    try {
      made = new SceneView(host.current!, graphics === "full");
    } catch {
      setFailed(true);
      return;
    }
    made.controls.listenToKeyEvents(host.current!);
    setView(made);
    return () => {
      setView(null);
      made.dispose();
    };
  }, [graphics]);

  useEffect(() => {
    if (typeof ref === "function") ref(view);
    else if (ref) ref.current = view;
  }, [ref, view]);

  useLayoutEffect(() => {
    if (view && size) view.resize(size.width, size.height, graphics === "full" ? Math.min(devicePixelRatio, 2) : 1);
  }, [view, size, graphics]);

  const fit = () => {
    const box = new Box3(new Vector3(...framing.min), new Vector3(...framing.max));
    view?.fit(box, framing.from ?? DEFAULT_FROM);
  };
  const ready = size !== null && size.width > 0;
  useLayoutEffect(() => {
    if (view && ready) fit();
  }, [view, ready, framing.key]);

  useEffect(() => (view && playback ? playback.onTime(view.invalidate) : undefined), [view, playback]);

  const latestSubject = useLatest(subject);
  const following = subject !== undefined && camera !== "orbit";
  useEffect(() => {
    if (!view || !following) return;
    view.controls.enablePan = false;
    const stop = view.onFrame(({ controls, camera: eye }) => {
      const at = latestSubject.current?.();
      if (!at) return;
      const step = new Vector3(...at).sub(controls.target);
      controls.target.add(step);
      if (camera === "follow") eye.position.add(step);
      eye.lookAt(controls.target);
    }, "camera");
    return () => {
      stop();
      view.controls.enablePan = true;
    };
  }, [view, following, camera, latestSubject]);

  if (failed) {
    return (
      <EmptyState icon={WarningIcon} title="3D views need WebGL">
        This browser cannot draw them right now. Turning on hardware acceleration in its settings, or updating the graphics driver, usually helps. Everything else works without it.
      </EmptyState>
    );
  }
  const capture = () =>
    void view?.screenshot().then((blob) => download(blob, `${imageName}.png`), (error: unknown) => toast.error("The image could not be created", error));
  return (
    <div ref={host} className={cx(styles.viewer, className)} role="group" aria-roledescription="3D view" aria-label={label} tabIndex={0}>
      {view && (
        <ViewContext value={view}>
          <div className={styles.overlay}>
            {children}
            <div className={styles.tools}>
              {tools}
              <IconButton icon={FitIcon} label="Fit to view" size="sm" onClick={fit} />
              <IconButton icon={CameraIcon} label="Save an image" size="sm" onClick={capture} />
            </div>
          </div>
        </ViewContext>
      )}
    </div>
  );
}
