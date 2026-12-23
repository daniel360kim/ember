import { useRef, type ReactNode } from "react";
import { Vector3 } from "three";
import type { Vec3 } from "./frames";
import styles from "./scene.module.css";
import { useSceneFrame } from "./Viewer";

interface SceneLabelProps {
  /** World position; null hides the label. */
  at: () => Vec3 | null;
  children: ReactNode;
}

/** Text that stays at a point of the scene, always the same size. */
export function SceneLabel({ at, children }: SceneLabelProps) {
  const ref = useRef<HTMLSpanElement>(null);
  useSceneFrame(({ camera, renderer }) => {
    const element = ref.current;
    if (!element) return;
    const point = at();
    const p = point && new Vector3(...point).project(camera);
    const visible = p !== null && p.z < 1 && Math.abs(p.x) < 1 && Math.abs(p.y) < 1;
    element.style.visibility = visible ? "visible" : "hidden";
    if (!visible) return;
    const { clientWidth, clientHeight } = renderer.domElement;
    element.style.transform = `translate(${((p.x + 1) / 2) * clientWidth}px, ${((1 - p.y) / 2) * clientHeight}px) translate(-50%, -50%)`;
  });
  return (
    <span ref={ref} className={styles.label}>
      {children}
    </span>
  );
}
