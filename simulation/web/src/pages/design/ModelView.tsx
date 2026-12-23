import { useMemo } from "react";
import type { VehicleSpec } from "../../api/specs";
import type { Analysis } from "../../api/types";
import { theme } from "../../lib/theme";
import { Arrow, LaunchSite, meshBox, motorsOf, RocketModel, SceneLabel, useMeshFraming, Viewer, type Framing, type RocketPose, type Vec3 } from "../../scene";
import { useVehicle, useVehicleMesh, type VehicleMesh } from "../../state/vehicle";
import { EmptyState, IconButton, useCommands, XRayIcon } from "../../ui";
import { useDesign } from "./design";

interface ModelViewProps {
  spec: VehicleSpec;
  analysis: Analysis | null;
  /** Mesh component that is highlighted. */
  selected: string | null;
  onSelect: (name: string | null) => void;
}

/** The rocket on its pad, or its tail in the air while somebody tries the gimbal. */
export function ModelView({ spec, analysis, selected, onSelect }: ModelViewProps) {
  const id = useVehicle((s) => s.id);
  const { mesh, error } = useVehicleMesh();
  const chosen = useDesign((s) => s.xray);
  const deflection = useDesign((s) => s.deflection);
  const framing = useMeshFraming(mesh, id ?? "");
  const motors = useMemo(() => (analysis ? motorsOf(spec, analysis.stations) : []), [spec, analysis]);
  const trial = useMemo(() => (mesh && analysis && deflection ? trialOf(mesh, analysis, motors) : null), [mesh, analysis, motors, deflection !== null]);
  const inside = mesh?.components.find((c) => c.name === selected)?.internal ?? false;
  const xray = chosen ?? (inside || trial !== null);
  const toggle = () => useDesign.setState({ xray: !xray });
  useCommands([{ id: "design.xray", section: "Design", title: xray ? "Switch X-ray off" : "Look inside with X-ray", keywords: "xray transparent internal", icon: XRayIcon, keys: "x", run: toggle }]);
  if (error && !mesh) return <EmptyState title="The shape could not be drawn">{error}</EmptyState>;
  return (
    <Viewer
      label={`3D model of ${spec.name}`}
      framing={trial?.framing ?? framing}
      tools={<IconButton icon={XRayIcon} label="X-ray" keys="x" size="sm" active={xray} onClick={toggle} />}
      imageName={spec.name}
    >
      <LaunchSite />
      {mesh && <RocketModel mesh={mesh} motors={motors} xray={xray} selected={trial ? null : selected} onSelect={onSelect} pose={trial ? () => trial.pose(useDesign.getState().deflection) : undefined} />}
      {trial && <ThrustLine trial={trial} />}
    </Viewer>
  );
}

interface Trial {
  framing: Framing;
  pose: (deflection: readonly [number, number] | null) => RocketPose;
  pivot: Vec3;
  cg: Vec3;
}

const RAD = Math.PI / 180;

/** Lifts the rocket off the ground and looks at its tail, where the motor swings. */
function trialOf(mesh: VehicleMesh, analysis: Analysis, motors: ReturnType<typeof motorsOf>): Trial | null {
  const steered = motors.find((m) => m.pivot !== null);
  const motor = analysis.motors.find((m) => m.mount === steered?.name);
  if (!steered || steered.pivot === null || !motor) return null;
  const { min, max } = meshBox(mesh);
  const lift = Math.max(0.35, 3 * motor.length);
  const at = (station: number): Vec3 => [0, 0, station - min.z + lift];
  const width = Math.max(max.x - min.x, 0.6 * motor.length);
  const below = at(analysis.stations[steered.name]?.[0] ?? 0)[2] - 1.1 * motor.length;
  const above = Math.max(at(steered.pivot)[2] + motor.length, Math.min(at(analysis.cg.loaded)[2] + 0.05, below + 5 * motor.length));
  return {
    framing: { min: [-width / 2, -width / 2, below], max: [width / 2, width / 2, above], key: `trial ${steered.name}`, from: { azimuthDeg: 150, elevationDeg: 6 } },
    pose: (deflection) => ({ position: at(0), quaternion: [0, 0, 0, 1], cg: 0, gimbal: [(deflection?.[0] ?? 0) * RAD, (deflection?.[1] ?? 0) * RAD], thrust: motor.average_thrust }),
    pivot: at(steered.pivot),
    cg: at(analysis.cg.loaded),
  };
}

/** The line of thrust passes the CG at a distance, and that distance is the lever arm. */
function ThrustLine({ trial: { pivot, cg } }: { trial: Trial }) {
  const direction = (): Vec3 => {
    const [x, y] = useDesign.getState().deflection ?? [0, 0];
    return [Math.tan(x * RAD), Math.tan(y * RAD), 1];
  };
  const length = 1.12 * (cg[2] - pivot[2]);
  return (
    <>
      <Arrow color={theme.ember} arrow={() => ({ from: pivot, vector: direction().map((v) => v * length) as Vec3 })} />
      <SceneLabel at={() => [pivot[0], pivot[1], pivot[2]]}>pivot</SceneLabel>
      <SceneLabel at={() => cg}>CG</SceneLabel>
    </>
  );
}
