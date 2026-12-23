import { useEffect, useState } from "react";
import { Quaternion, Vector3 } from "three";
import { formatNumber } from "../../lib/format";
import { useSceneView, type RocketPose } from "../../scene";
import styles from "./aero.module.css";
import { readOffOf } from "./FlowObjects";

interface Reading {
  left: number;
  top: number;
  /** Beyond the middle of the view, where the text goes to the left of the pointer. */
  flipped: boolean;
  label: string;
  value: number;
  /** m from the tail */
  station: number;
}

/** The number under the pointer: on the skin, or in a slice where there is flow. */
export function Probe({ pose }: { pose: RocketPose }) {
  const view = useSceneView();
  const [reading, setReading] = useState<Reading | null>(null);
  useEffect(() => {
    const canvas = view.renderer.domElement;
    const toBody = new Quaternion(...pose.quaternion).invert();
    const find = (event: PointerEvent): Reading | null => {
      const objects = view.scene.children.filter((o) => readOffOf(o));
      for (const hit of view.pick(event, objects)) {
        const read = readOffOf(hit.object)!(hit);
        if (!read) continue;
        const box = canvas.getBoundingClientRect();
        const left = event.clientX - box.left;
        const station = hit.point.clone().sub(new Vector3(...pose.position)).applyQuaternion(toBody).z + pose.cg;
        return { ...read, left, top: event.clientY - box.top, flipped: left > box.width / 2, station };
      }
      return null;
    };
    const onMove = (event: PointerEvent) => setReading(event.buttons === 0 ? find(event) : null);
    const onLeave = () => setReading(null);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerleave", onLeave);
    return () => {
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerleave", onLeave);
    };
  }, [view, pose]);
  if (!reading) return null;
  const { left, top, flipped, label, value, station } = reading;
  return (
    <div className={styles.probe} style={{ transform: `translate(${left + (flipped ? -14 : 14)}px, ${top + 14}px)${flipped ? " translateX(-100%)" : ""}` }}>
      {label} <span className="num">{formatNumber(Number(value.toFixed(4)), 3)}</span>
      <br />
      <span className="dim">
        <span className="num">{formatNumber(station * 1000, 3)}</span> mm from the tail
      </span>
    </div>
  );
}
