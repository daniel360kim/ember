import { useLayoutEffect, useRef } from "react";
import { useSceneFrame, useSceneView, type Vec3 } from "../../../scene";

/** Seconds that the camera takes from one subject to the next. */
const TRAVEL = 0.55;

/** The way that the camera still has to go after it was given another subject. */
export class Approach {
  private from: Vec3 = [0, 0, 0];
  private began = -Infinity;
  /** Logarithm of how much farther away it was. */
  private farther = 0;
  private done = 1;

  begin(from: Vec3, farther: number): void {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) [this.from, this.began, this.done] = [[0, 0, 0], -Infinity, 0];
    else [this.from, this.began, this.done] = [from, performance.now(), 0];
    this.farther = farther;
  }

  /** Share of the way still to go. */
  private get left(): number {
    const passed = Math.min(1, (performance.now() - this.began) / (1000 * TRAVEL));
    return (1 - passed) ** 3;
  }

  get moving(): boolean {
    return this.done < 1;
  }

  shifted([x, y, z]: Vec3): Vec3 {
    const { left, from } = this;
    return left > 0 ? [x + from[0] * left, y + from[1] * left, z + from[2] * left] : [x, y, z];
  }

  /** Factor for the distance of the camera since the last call. */
  closer(): number {
    const done = 1 - this.left;
    const factor = Math.exp(-this.farther * (done - this.done));
    this.done = done;
    return factor;
  }
}

/** Takes the camera to a rocket when one is chosen, and back to where it was when it is let go. */
export function Travel({ approach, target, selected, distance }: { approach: Approach; target: () => Vec3; selected: number | null; distance: number }) {
  const view = useSceneView();
  const before = useRef<{ selected: number | null; distance: number }>({ selected: null, distance: 0 });
  useLayoutEffect(() => {
    const last = before.current;
    if (last.selected === selected) return;
    const { camera, controls } = view;
    const now = camera.position.distanceTo(controls.target);
    const [x, y, z] = target();
    // Another rocket is looked at from as far as the last one.
    const wanted = selected === null ? last.distance || now : last.selected === null ? distance : now;
    approach.begin([controls.target.x - x, controls.target.y - y, controls.target.z - z], Math.log(now / wanted));
    before.current = { selected, distance: last.selected === null ? now : last.distance };
    view.invalidate();
  }, [view, selected]);
  useSceneFrame(({ camera, controls, invalidate }) => {
    if (!approach.moving) return;
    camera.position.sub(controls.target).multiplyScalar(approach.closer()).add(controls.target);
    invalidate();
  }, "camera");
  return null;
}
