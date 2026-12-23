import { useLayoutEffect } from "react";
import { UP, type Vec3 } from "./frames";
import { useSceneFrame, useSceneView } from "./Viewer";

/** Where a camera is, what it looks at, and how. */
export interface CameraPose {
  eye: Vec3;
  target: Vec3;
  /** What is up in the picture; the zenith unless it says otherwise. */
  up?: Vec3;
  /** Angle of view from bottom to top, deg. */
  fov: number;
}

/**
 * Holds the camera for as long as it is mounted, instead of the user: on board, or in the hands of
 * somebody with a telephoto lens. `pose` is read before every frame; null leaves the camera alone.
 */
export function CameraMount({ pose }: { pose: () => CameraPose | null }) {
  const view = useSceneView();
  useLayoutEffect(() => {
    const { camera, controls } = view;
    const { fov } = camera;
    controls.enabled = false;
    return () => {
      controls.enabled = true;
      camera.fov = fov;
    };
  }, [view]);
  useSceneFrame(({ camera, controls }) => {
    const at = pose();
    if (!at) return;
    camera.fov = at.fov;
    camera.position.set(...at.eye);
    controls.target.set(...at.target);
    if (at.up) camera.up.set(...at.up);
    camera.lookAt(controls.target);
    camera.up.copy(UP); // the controls count on it
  }, "camera");
  return null;
}
