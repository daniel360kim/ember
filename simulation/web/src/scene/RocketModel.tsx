import { useEffect, useMemo, useRef } from "react";
import { useLatest } from "../lib/dom";
import type { VehicleMesh } from "../state/vehicle";
import type { RocketPose } from "./frames";
import type { MotorPlacement } from "./motors";
import { meshBox, RocketObject } from "./RocketObject";
import { useSceneFrame, useSceneObject, useSceneView, type Framing } from "./Viewer";

interface RocketModelProps {
  mesh: VehicleMesh;
  /** Where it is, once or read before every frame. By default it stands on the origin. */
  pose?: RocketPose | (() => RocketPose | null);
  /** From `motorsOf`: which motors swing on a gimbal, and where flames come out. */
  motors?: MotorPlacement[];
  /** Makes the skin transparent so that the inside shows. */
  xray?: boolean;
  selected?: string | null;
  /** Called with a component name on a click, or null for a click on nothing. */
  onSelect?: (name: string | null) => void;
}

const NONE: MotorPlacement[] = [];
/** Pointing at larger meshes does not change the cursor: finding out would take too long for every move. */
const HOVER_LIMIT = 200_000;

/** Framing for a Viewer that shows the vehicle standing on the ground. */
export function frameMesh(mesh: VehicleMesh): Framing {
  const { min, max } = meshBox(mesh);
  return { min: [min.x, min.y, 0], max: [max.x, max.y, max.z - min.z] };
}

/** An empty pad, seen as if a rocket of usual size stood there. */
const PAD: Framing = { min: [-0.3, -0.3, 0], max: [0.3, 0.3, 1.2] };

/** Growing by more than this, a shape no longer fits into the picture. */
const OUTGROWN = 1.12;

/**
 * Framing for a Viewer that stays while vehicles come and go. The camera moves when a shape
 * with another `key` arrives or when an edit makes it much larger or smaller, not while it is
 * loading and not with every edit.
 */
export function useMeshFraming(mesh: VehicleMesh | null, key: string): Framing {
  const latest = useRef(PAD);
  const framed = useRef({ key: "", size: 0, count: 0 });
  return useMemo(() => {
    if (mesh && mesh.components.length > 0) {
      const framing = frameMesh(mesh);
      const size = Math.max(...framing.max.map((v, i) => v - framing.min[i]!));
      const last = framed.current;
      if (key !== last.key || size > OUTGROWN * last.size || size < last.size / 2) framed.current = { key, size, count: last.count + 1 };
      latest.current = { ...framing, key: `${key} ${framed.current.count}` };
    }
    return latest.current;
  }, [mesh, key]);
}

/** A vehicle: coloured components, optional x-ray, selection, swinging motors and exhaust. */
export function RocketModel({ mesh, pose, motors = NONE, xray = false, selected = null, onSelect }: RocketModelProps) {
  const view = useSceneView();
  // Every analysis brings a new but usually equal list; the scene is rebuilt only when it differs.
  const placed = useMemo(() => motors, [JSON.stringify(motors)]);
  const rocket = useSceneObject(() => {
    const made = new RocketObject(mesh, placed);
    made.standOnGround();
    return made;
  }, [mesh, placed]);

  useEffect(() => {
    rocket?.paint(xray, selected);
    view.invalidate();
  }, [rocket, view, xray, selected]);

  useSceneFrame(() => {
    if (pose) rocket?.setPose(typeof pose === "function" ? pose() : pose);
  });
  const standing = pose === undefined;
  useEffect(() => {
    if (!standing) return;
    rocket?.standOnGround();
    view.invalidate();
  }, [rocket, view, standing]);

  const select = useLatest(onSelect);
  const clickable = onSelect !== undefined;
  useEffect(() => {
    if (!rocket || !clickable) return;
    const canvas = view.renderer.domElement;
    const find = (event: PointerEvent): string | null => {
      const hits = view.pick(event, rocket.parts.map((p) => p.body)).flatMap((hit) => rocket.parts.find((p) => p.body === hit.object) ?? []);
      return (hits.find((p) => p.internal === xray) ?? hits[0])?.name ?? null;
    };
    let start: { x: number; y: number } | null = null;
    const onDown = (event: PointerEvent) => (start = { x: event.clientX, y: event.clientY });
    const onUp = (event: PointerEvent) => {
      // A drag turns the camera and selects nothing.
      if (start && event.button === 0 && Math.hypot(event.clientX - start.x, event.clientY - start.y) < 4) select.current?.(find(event));
      start = null;
    };
    const onMove = (event: PointerEvent) => {
      if (event.buttons === 0 && rocket.triangles < HOVER_LIMIT) canvas.style.cursor = find(event) ? "pointer" : "";
    };
    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointermove", onMove);
    return () => {
      canvas.style.cursor = "";
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointermove", onMove);
    };
  }, [rocket, view, clickable, xray, select]);

  return null;
}
