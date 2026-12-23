import { useMemo, useState } from "react";
import { Box3, Quaternion, Vector3 } from "three";
import type { ColorScale } from "../../lib/color";
import { formatNumber } from "../../lib/format";
import { theme } from "../../lib/theme";
import { Arrow, bodyToWorld, ColorBar, SceneLabel, tunnelAttitude, Viewer, type Framing, type RocketPose, type Vec3, type Viewpoint } from "../../scene";
import { IconButton, LockIcon, Segmented, UnlockIcon } from "../../ui";
import styles from "./aero.module.css";
import { FLOW_QUANTITIES, scalarField, type Flow, type FlowQuantity } from "./flow";
import { PressureSurface, SlicePlane, StationMark, Streamlines } from "./FlowObjects";
import { setLook, usePage } from "./page";
import { Probe } from "./Probe";
import { centredScale, scaleFor } from "./scales";
import { shownSlices } from "./slices";
import { smoothCorners } from "./surface";

type View = "free" | "side" | "front";

/** The air comes from the left. Seen from much higher up, a rocket in line with it would look tilted. */
const VIEWS: Record<View, Viewpoint> = { free: { azimuthDeg: 212, elevationDeg: 9 }, side: { azimuthDeg: 180, elevationDeg: 0 }, front: { azimuthDeg: 270, elevationDeg: 0 } };

/** What is known about the vehicle and the numbers of the solution, besides the flow itself. */
export interface FlowFacts {
  length: number;
  diameter: number;
  /** Station of the centre of gravity at liftoff. */
  cg: number | null;
  cp: number | null;
  /** N; null while the air density is not known. */
  normalForce: number | null;
  axialForce: number | null;
  /** Largest coefficients of the run, which set the length of the arrows and the room they get. */
  largest: { ca: number; cn: number };
}

interface FlowViewerProps {
  flow: Flow;
  facts: FlowFacts;
  /** The camera starts afresh when this changes. */
  run: string;
  imageName: string;
}

/** A flow solution in three dimensions, as in a wind tunnel that blows from left to right. */
export function FlowViewer({ flow, facts, run, imageName }: FlowViewerProps) {
  const { look } = usePage();
  const [view, setView] = useState<View>("free");
  const { length, diameter, cg, cp } = facts;
  const pose = useMemo((): RocketPose => ({ position: [0, 0, 0], quaternion: tunnelAttitude(flow.alpha, flow.phi).toArray(), cg: length / 2 }), [flow.alpha, flow.phi, length]);
  const corners = useMemo(() => flow.surface && smoothCorners(flow.surface), [flow.surface]);
  const { quantity, slices } = shownSlices(flow.slices, look);

  const own = useMemo(() => (corners ? centredScale(faceMeans(corners.values), 0, 0.02, corners.areas) : null), [corners]);
  const skin = look.held.skin ?? own;
  const known = flow.surface?.cp ? skin : null;
  const fields = useMemo(() => new Map(quantity ? flow.slices.flatMap((s) => (scalarField(s, quantity) ? [[s, scalarField(s, quantity)!]] : [])) : []), [flow.slices, quantity]);
  const fitted = useMemo(() => (quantity ? scaleFor(quantity, sampled([...fields.values()])) : null), [fields, quantity]);
  const sliceScale = quantity === "cp" && known ? known : quantity && (look.held[quantity] ?? fitted);

  const wake = arrowScale(facts) * facts.largest.ca;
  const framing = useMemo((): Framing => ({ ...boxOf(pose, length, flow.surface?.vertices, diameter, wake), from: VIEWS[view], key: `${run}/${view}` }), [pose, length, diameter, wake, flow.surface, view, run]);
  const sonic = quantity === "mach" && sliceScale && sliceScale.min < 1 && sliceScale.max > 1;
  const bars: { id: FlowQuantity | "skin"; label: string; scale: ColorScale; note?: string }[] = [
    ...(known ? [{ id: "skin" as const, label: quantity === "cp" ? FLOW_QUANTITIES.cp.legend : "Pressure on the skin", scale: known }] : []),
    ...(quantity && sliceScale && slices.length > 0 && sliceScale !== known ? [{ id: quantity, label: FLOW_QUANTITIES[quantity].legend, scale: sliceScale, note: sonic ? "white line: Mach 1" : undefined }] : []),
  ];
  return (
    <Viewer
      label={`Flow around the vehicle at Mach ${formatNumber(flow.mach)} and ${formatNumber((flow.alpha * 180) / Math.PI, 3)} degrees`}
      framing={framing}
      imageName={imageName}
      tools={<Segmented size="sm" label="View" options={[{ value: "free", label: "3D" }, { value: "side", label: "Side" }, { value: "front", label: "Front" }]} value={view} onChange={setView} />}
    >
      {corners && skin && <PressureSurface corners={corners} scale={skin} pose={pose} />}
      {quantity && sliceScale && slices.map((slice) => {
        const values = fields.get(slice);
        return values && <SlicePlane key={slice.name + slice.origin.join()} slice={slice} quantity={quantity} values={values} scale={sliceScale} pose={pose} />;
      })}
      {look.streamlines && slices.map((slice) => <Streamlines key={slice.name + slice.origin.join()} slice={slice} pose={pose} />)}
      {look.forces && <Forces flow={flow} facts={facts} pose={pose} />}
      {look.forces && cg !== null && <StationMark station={cg} radius={0.62 * diameter} color={theme.text} label={`CG ${formatNumber(cg * 1000, 3)} mm`} pose={pose} />}
      {look.forces && cp !== null && <StationMark station={cp} radius={0.62 * diameter} color={theme.accent} label={`CP ${formatNumber(cp * 1000, 3)} mm`} below pose={pose} />}
      <Probe pose={pose} />
      <div className={styles.legends}>
        {bars.map(({ id, label, scale, note }) => {
          const held = look.held[id] !== undefined;
          return (
            <div key={id} className={styles.legend}>
              <ColorBar label={label} scale={scale} note={note} />
              <IconButton
                icon={held ? LockIcon : UnlockIcon} size="sm" active={held} label={held ? "Fit the colours to every condition" : "Keep these colours for other conditions"}
                onClick={() => setLook({ held: { ...look.held, [id]: held ? undefined : scale } })}
              />
            </div>
          );
        })}
      </div>
    </Viewer>
  );
}

/** Length of an arrow over its coefficient, m. The longest one of a run takes a quarter of the vehicle. */
const arrowScale = ({ length, largest }: FlowFacts): number => (0.24 * length) / Math.max(largest.ca, largest.cn, 1e-6);

/** Arrows for the two parts of the aerodynamic force, to the same scale for every condition of the run. */
function Forces({ flow, facts, pose }: { flow: Flow; facts: FlowFacts; pose: RocketPose }) {
  const { diameter, cp, normalForce, axialForce } = facts;
  const arrow = (station: number, direction: Vec3, coefficient: number) => {
    const from = bodyToWorld(pose, [0, 0, station]);
    const vector = new Vector3(...direction).applyQuaternion(new Quaternion(...pose.quaternion)).multiplyScalar(arrowScale(facts) * coefficient);
    return { from: from.toArray(), vector: vector.toArray(), middle: from.clone().addScaledVector(vector, 0.5), tip: from.clone().add(vector) };
  };
  const normal = flow.cn !== null && cp !== null ? arrow(cp, [-Math.cos(flow.phi), -Math.sin(flow.phi), 0], flow.cn) : null;
  const axial = flow.ca !== null ? arrow(0, [0, 0, -1], flow.ca) : null;
  const text = (name: string, force: number | null, coefficient: number | null) => (force === null ? `${name} ${formatNumber(coefficient, 3)}` : `${name} ${formatNumber(force, 3)} N`);
  return (
    <>
      {normal && <Arrow arrow={() => normal} />}
      {normal && <SceneLabel at={() => [normal.tip.x, normal.tip.y, normal.tip.z + 0.3 * diameter]}>{text("Normal force", normalForce, flow.cn)}</SceneLabel>}
      {axial && <Arrow arrow={() => axial} />}
      {axial && <SceneLabel at={() => [axial.middle.x, axial.middle.y, axial.middle.z - 0.8 * diameter]}>{text("Axial force", axialForce, flow.ca)}</SceneLabel>}
    </>
  );
}

const faceMeans = (corners: Float32Array): Float32Array => Float32Array.from({ length: corners.length / 3 }, (_, f) => (corners[3 * f]! + corners[3 * f + 1]! + corners[3 * f + 2]!) / 3);

/** Enough points of several fields to fit a scale to. */
function sampled(fields: readonly Float32Array[]): number[] {
  return fields.flatMap((field) => {
    const stride = Math.ceil(field.length / 10_000);
    return Array.from({ length: Math.floor(field.length / stride) }, (_, i) => field[i * stride]!);
  });
}

/** Extent of the vehicle in the tunnel, with some of the flow around it. `wake`: length of the longest arrow behind it. */
function boxOf(pose: RocketPose, length: number, vertices: Float32Array | undefined, diameter: number, wake: number): Pick<Framing, "min" | "max"> {
  let reach = diameter / 2;
  if (vertices) for (let i = 0; i < vertices.length; i += 3) reach = Math.max(reach, Math.hypot(vertices[i]!, vertices[i + 1]!));
  const turn = new Quaternion(...pose.quaternion);
  const box = new Box3();
  for (const x of [-reach, reach]) for (const y of [-reach, reach]) for (const z of [-length / 2, length / 2]) box.expandByPoint(new Vector3(x, y, z).applyQuaternion(turn));
  box.min.add(new Vector3(-0.3 * diameter, 0, -0.8 * diameter));
  box.max.add(new Vector3(Math.max(1.8 * diameter, wake + 0.05 * length), 0, 0.8 * diameter));
  return { min: box.min.toArray(), max: box.max.toArray() };
}
