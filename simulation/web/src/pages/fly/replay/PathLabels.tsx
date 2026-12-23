import { useRef } from "react";
import { Vector3 } from "three";
import { useSceneFrame, type Vec3 } from "../../../scene";
import styles from "../fly.module.css";

export interface PathLabel {
  id: string;
  at: Vec3;
  text: string;
}

/** Least distance between the lines of two labels that would overlap, px. */
const LINE = 17;
/** The lower right corner of the picture, where the legend lies, px. */
const LEGEND = { width: 172, height: 80 };

/** Names at points of the scene, with a dot at each. Those that would cover each other move down. */
export function PathLabels({ labels }: { labels: readonly PathLabel[] }) {
  const host = useRef<HTMLDivElement>(null);
  useSceneFrame(({ camera, renderer }) => {
    const elements = host.current ? ([...host.current.children] as HTMLElement[]) : [];
    const { clientWidth, clientHeight } = renderer.domElement;
    const placed: { left: number; right: number; y: number }[] = [];
    labels.forEach(({ at }, i) => {
      const element = elements[i];
      if (!element) return;
      const p = new Vector3(...at).project(camera);
      const visible = p.z < 1 && Math.abs(p.x) < 1.02 && Math.abs(p.y) < 1.02;
      element.style.visibility = visible ? "visible" : "hidden";
      if (!visible) return;
      const [x, y] = [((p.x + 1) / 2) * clientWidth, ((1 - p.y) / 2) * clientHeight];
      const text = element.lastElementChild as HTMLElement;
      const width = text.offsetWidth;
      // To the left of its point when there is no room on the right.
      const edge = clientWidth - (y > clientHeight - LEGEND.height ? LEGEND.width : 0);
      const left = x + 10 + width > edge ? x - 10 - width : x + 10;
      let line = y;
      for (const other of placed.toSorted((a, b) => a.y - b.y)) if (left < other.right && left + width > other.left && Math.abs(line - other.y) < LINE) line = other.y + LINE;
      placed.push({ left, right: left + width, y: line });
      element.style.transform = `translate(${x}px, ${y}px)`;
      text.style.transform = `translate(${left - x}px, ${line - y}px) translateY(-50%)`;
    });
  });
  return (
    <div ref={host} className={styles.pathLabels}>
      {labels.map((label) => (
        <span key={label.id}>
          <i />
          <span>{label.text}</span>
        </span>
      ))}
    </div>
  );
}
