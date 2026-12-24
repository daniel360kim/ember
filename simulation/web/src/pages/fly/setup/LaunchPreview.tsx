import { useMemo, type ReactNode } from "react";
import { Vector3 } from "three";
import type { VehicleSpec } from "../../../api/specs";
import type { Analysis } from "../../../api/types";
import { airAt, compassPoint } from "../../../domain/weather";
import { formatNumber } from "../../../lib/format";
import { theme } from "../../../lib/theme";
import { Arrow, LaunchSite, launchAttitude, meshBox, motorsOf, RocketModel, SceneLabel, Viewer, type Framing, type RocketPose, type Vec3 } from "../../../scene";
import type { VehicleMesh } from "../../../state/vehicle";
import type { Mission } from "./mission";
import { useProfile } from "./profile";

/** Heights of the arrows beside the rocket, as shares of what stands there. */
const HEIGHTS = [0.25, 0.5, 0.75, 1];
/** m/s; a wind this strong gives an arrow half as long as the picture is high. */
const STRONG = 6;

interface LaunchPreviewProps {
  /** Identifies the vehicle; the camera starts afresh with another one. */
  id: string;
  vehicle: VehicleSpec;
  mesh: VehicleMesh | null;
  analysis: Analysis | null;
  mission: Pick<Mission, "launch" | "environment">;
  /** Laid over the picture. */
  children?: ReactNode;
}

/** The rocket as it stands at the field before the launch: on its rail or rod, in the wind. */
export function LaunchPreview({ id, vehicle, mesh, analysis, mission, children }: LaunchPreviewProps) {
  const { data: profile } = useProfile(mission.environment);
  const motors = useMemo(() => (analysis ? motorsOf(vehicle, analysis.stations) : []), [vehicle, analysis]);
  const { launch } = mission;
  const box = useMemo(() => mesh && mesh.components.length > 0 && meshBox(mesh), [mesh]);
  const size = box ? box.max.z - box.min.z : 1;
  const guide = launch.mode === "rail" ? launch.rail_length : 0;
  const attitude = useMemo(() => launchAttitude(launch.elevation_deg, launch.azimuth_deg, launch.roll_deg), [launch.elevation_deg, launch.azimuth_deg, launch.roll_deg]);
  const pose = useMemo((): RocketPose => ({ position: new Vector3(0, 0, box ? -box.min.z : 0).applyQuaternion(attitude).add(new Vector3(0, 0, launch.height)).toArray(), quaternion: attitude.toArray(), cg: 0 }), [attitude, launch.height, box]);
  // A flight that starts in the air is looked at up there.
  const floor = launch.mode === "free" ? Math.max(0, launch.height - size) : 0;
  const height = Math.max(size + launch.height - floor, guide);
  const framing = useMemo(
    (): Framing => ({ min: [-0.4 * height, -0.4 * height, floor], max: [0.4 * height, 0.4 * height, floor + height], from: { azimuthDeg: 128, elevationDeg: 11 }, key: `${id} ${launch.mode} ${floor} ${Math.round(4 * Math.log2(height))}` }),
    [height, floor, id, launch.mode],
  );

  // The highest arrow, which has a label, is in the air that meets the rocket when it leaves the guide.
  const wind = profile ? HEIGHTS.map((share) => airAt(profile, floor + share * height)) : [];
  const last = wind.at(-1);
  const angle = ((last?.from ?? 0) * Math.PI) / 180;
  const upwind = [Math.sin(angle), Math.cos(angle)] as const;
  return (
    <Viewer label={`${vehicle.name} before the launch`} framing={framing} imageName={`${vehicle.name} on the pad`}>
      <LaunchSite rail={guide > 0 ? { length: guide, elevationDeg: launch.elevation_deg, azimuthDeg: launch.azimuth_deg, offset: box ? box.max.x : undefined } : undefined} />
      {mesh && <RocketModel mesh={mesh} motors={motors} pose={pose} />}
      {wind.filter((air) => air.wind > 0.05).map((air) => {
        const length = (0.5 * height * Math.min(air.wind, 1.6 * STRONG)) / STRONG;
        const from: Vec3 = [upwind[0] * (length + 0.3 * height), upwind[1] * (length + 0.3 * height), air.height];
        return <Arrow key={air.height} color={theme.textDim} arrow={() => ({ from, vector: [-upwind[0] * length, -upwind[1] * length, 0] })} />;
      })}
      {last && last.wind > 0.05 && (
        <SceneLabel at={() => [upwind[0] * 0.45 * height, upwind[1] * 0.45 * height, floor + 1.08 * height]}>
          {formatNumber(last.wind, 2)} m/s from {compassPoint(last.from)}
        </SceneLabel>
      )}
      {children}
    </Viewer>
  );
}
