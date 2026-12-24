import { useEffect, useState } from "react";
import { Vector3 } from "three";
import { useLatest } from "../../../lib/dom";
import type { Playback } from "../../../playback";
import { useSceneView, type Vec3 } from "../../../scene";
import styles from "../train.module.css";
import { endingText, type Crowd } from "./crowd";

/** How close the pointer has to come to a rocket, px. */
const NEAR = 12;

interface PickerProps {
  crowd: Crowd;
  playback: Playback;
  /** Tail and nose of a rocket that is in the picture. */
  endsOf: (n: number) => [Vec3, Vec3] | null;
  selected: number | null;
  onSelect: (rocket: number | null) => void;
}

/** Tells which rocket the pointer is at, and takes the camera there on a click. */
export function Picker({ crowd, playback, endsOf, selected, onSelect }: PickerProps) {
  const view = useSceneView();
  const [near, setNear] = useState<{ n: number; x: number; y: number } | null>(null);
  const latest = useLatest({ crowd, endsOf, onSelect });
  useEffect(() => {
    const canvas = view.renderer.domElement;
    const point = new Vector3();
    const find = (event: PointerEvent) => {
      const box = canvas.getBoundingClientRect();
      const [px, py] = [event.clientX - box.left, event.clientY - box.top];
      const onScreen = (at: Vec3): [number, number] | null => {
        point.set(...at).project(view.camera);
        return point.z < 1 ? [((point.x + 1) / 2) * box.width, ((1 - point.y) / 2) * box.height] : null;
      };
      let best: { n: number; x: number; y: number } | null = null;
      let reach = NEAR;
      for (let n = 0; n < latest.current.crowd.count; n++) {
        const [tail, nose] = latest.current.endsOf(n)?.map(onScreen) ?? [];
        if (!tail || !nose) continue;
        const [dx, dy] = [nose[0] - tail[0], nose[1] - tail[1]];
        const along = Math.min(1, Math.max(0, ((px - tail[0]) * dx + (py - tail[1]) * dy) / (dx * dx + dy * dy || 1)));
        const [x, y] = [tail[0] + along * dx, tail[1] + along * dy];
        const d = Math.hypot(px - x, py - y);
        if (d < reach) [best, reach] = [{ n, x, y }, d];
      }
      return best;
    };
    let pressed = { x: 0, y: 0 };
    const onMove = (event: PointerEvent) => {
      const found = event.buttons === 0 ? find(event) : null;
      canvas.style.cursor = found ? "pointer" : "";
      setNear(found);
    };
    const onDown = (event: PointerEvent) => (pressed = { x: event.clientX, y: event.clientY });
    const onUp = (event: PointerEvent) => {
      // A drag turns the camera and chooses nothing.
      if (event.button !== 0 || Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) >= 4) return;
      latest.current.onSelect(find(event)?.n ?? null);
    };
    const onLeave = () => setNear(null);
    const listeners = { pointermove: onMove, pointerdown: onDown, pointerup: onUp, pointerleave: onLeave };
    for (const [name, listener] of Object.entries(listeners)) canvas.addEventListener(name, listener as EventListener);
    return () => {
      canvas.style.cursor = "";
      for (const [name, listener] of Object.entries(listeners)) canvas.removeEventListener(name, listener as EventListener);
    };
  }, [view, latest]);
  // It has moved on while the clock runs.
  useEffect(() => playback.onTime(() => setNear(null)), [playback]);

  if (!near || near.n === selected || near.n >= crowd.count) return null;
  /** Beside the rocket, and never over an edge. */
  const place = (tip: HTMLDivElement | null) => {
    if (!tip) return;
    const { clientWidth, clientHeight } = view.renderer.domElement;
    const left = near.x + 14 + tip.offsetWidth > clientWidth ? near.x - 14 - tip.offsetWidth : near.x + 14;
    tip.style.transform = `translate(${left}px, ${Math.max(4, Math.min(near.y - tip.offsetHeight / 2, clientHeight - tip.offsetHeight - 4))}px)`;
  };
  return (
    <div ref={place} className={styles.pointed}>
      <strong>Rocket {near.n}</strong> <span className="dim">{endingText(crowd, near.n)}. Click to follow it.</span>
    </div>
  );
}
