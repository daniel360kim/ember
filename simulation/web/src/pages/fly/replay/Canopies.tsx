import {
  BufferAttribute, BufferGeometry, Color, DoubleSide, Float32BufferAttribute, Group, LineBasicMaterial, LineSegments, Mesh, MeshStandardMaterial, PlaneGeometry, Quaternion, SphereGeometry, Vector3,
} from "three";
import type { Playback } from "../../../playback";
import { bodyToWorld, NOSE, poseAt, useSceneFrame, useSceneObject } from "../../../scene";
import type { Flight } from "../../../state/flights";
import { trailOf } from "./cameras";
import type { Canopy } from "./stacks";

const GORES = 16;
const CLOTH = ["#D5DCE8", "#7F8BA3"];
/** Height of an inflated canopy over its radius. */
const ARCH = 0.85;
/** rad; two canopies on one line stand apart by as much. */
const APART = 0.22;

/** Cap of radius 1 with its rim at z = 0, in gores of two colours. */
function canopyGeometry(): BufferGeometry {
  const cap = new SphereGeometry(1, 2 * GORES, 10, 0, 2 * Math.PI, 0, Math.PI / 2).rotateX(Math.PI / 2).toNonIndexed();
  const position = cap.getAttribute("position");
  const colors = new Float32Array(3 * position.count);
  const [light, dark] = CLOTH.map((hex) => new Color(hex)) as [Color, Color];
  for (let i = 0; i < position.count; i += 3) {
    const [x, y] = [0, 1].map((axis) => [0, 1, 2].reduce((sum, k) => sum + (axis ? position.getY(i + k) : position.getX(i + k)), 0)) as [number, number];
    const gore = Math.floor(((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1) * GORES);
    for (let k = 0; k < 3; k++) (gore % 2 ? dark : light).toArray(colors, 3 * (i + k));
  }
  return cap.setAttribute("color", new BufferAttribute(colors, 3));
}

/** Lines from a rim of radius 1 at z = 1 to the origin. */
function lineGeometry(): BufferGeometry {
  const points = Array.from({ length: GORES / 2 }, (_, i) => (i / (GORES / 2)) * 2 * Math.PI).flatMap((a) => [0, 0, 0, Math.cos(a), Math.sin(a), 1]);
  return new BufferGeometry().setAttribute("position", new Float32BufferAttribute(points, 3));
}

function build(canopy: Canopy): Group {
  const group = new Group();
  const cloth = new MeshStandardMaterial({ side: DoubleSide, roughness: 0.95, ...(canopy.kind === "parachute" ? { vertexColors: true } : { color: CLOTH[0] }) });
  const geometry = canopy.kind === "parachute" ? canopyGeometry() : new PlaneGeometry(1, 1).rotateX(Math.PI / 2).translate(0, 0, 0.5);
  const body = new Mesh(geometry, cloth);
  body.castShadow = true;
  group.add(body, new LineSegments(lineGeometry(), new LineBasicMaterial({ color: "#8B94A7", transparent: true, opacity: 0.7 })));
  return group;
}

interface CanopiesProps {
  flight: Flight;
  canopies: readonly Canopy[];
  playback: Playback;
}

/** Everything that came out to slow the descent. */
export function Canopies({ flight, canopies, playback }: CanopiesProps) {
  return canopies.map((canopy, i) => <OpenCanopy key={canopy.id} canopy={canopy} lean={canopies.length > 1 ? (i % 2 ? APART : -APART) : 0} flight={flight} playback={playback} />);
}

/** Trails from its attachment against the air, and fills in the time it takes. */
function OpenCanopy({ canopy, lean, flight, playback }: { canopy: Canopy; lean: number; flight: Flight; playback: Playback }) {
  const group = useSceneObject(() => build(canopy), [canopy]);
  useSceneFrame(() => {
    if (!group) return;
    const { time } = playback;
    const pose = poseAt(flight, time);
    group.visible = pose !== null && time >= canopy.opens;
    if (!pose || !group.visible) return;
    const { open: share, away } = trailOf(flight, canopy, time);
    const open = Math.max(0.08, share);
    group.position.copy(bodyToWorld(pose, [0, 0, canopy.station]));
    group.quaternion.setFromUnitVectors(NOSE, away).multiply(new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), lean));
    const [body, lines] = group.children as [Mesh, LineSegments];
    if (canopy.kind === "streamer") {
      body.scale.set(canopy.width, 1, canopy.length * open);
      lines.visible = false;
      return;
    }
    const radius = (canopy.width / 2) * open;
    body.scale.set(radius, radius, ARCH * (canopy.width / 2));
    body.position.z = canopy.length;
    lines.scale.set(radius, radius, canopy.length);
  });
  return null;
}
