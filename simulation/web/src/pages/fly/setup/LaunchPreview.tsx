import { memo, useMemo } from "react";
import { Vector3 } from "three";
import type { VehicleSpec } from "../../../api/specs";
import type { Analysis } from "../../../api/types";
import { airAt, azimuthOf, compassPoint } from "../../../domain/weather";
import { formatNumber } from "../../../lib/format";
import { theme } from "../../../lib/theme";
import { Arrow, heading, LaunchSite, launchAttitude, meshBox, motorsOf, RocketModel, SceneLabel, Trajectory, Viewer, type Framing, type RocketPose, type Vec3 } from "../../../scene";
import type { Flight } from "../../../state/flights";
import type { VehicleMesh } from "../../../state/vehicle";
import { Segmented } from "../../../ui";
import { usePage, type PadView } from "../page";
import { extentOf, positionAt, sideOf } from "../replay/path";
import { PathLabels, type PathLabel } from "../replay/PathLabels";
import type { Mission } from "./mission";
import { useProfile } from "./profile";

/** Heights of the arrows for the wind, as shares of what is in the picture: the rocket on its rail, or its path. */
const HEIGHTS = [0.25, 0.5, 0.75, 1];
/** m/s; a wind this strong gives an arrow of the full length. */
const STRONG = 6;
/** That length, and how far the arrows stay away, as shares of the same height. A path needs more of the picture for itself. */
const ARROWS = { rocket: { length: 0.5, away: 0.3 }, path: { length: 0.3, away: 0.1 } };

interface LaunchPreviewProps {
  /** Identifies the vehicle; the camera starts afresh with another one. */
  id: string;
  vehicle: VehicleSpec;
  mesh: VehicleMesh | null;
  analysis: Analysis | null;
  mission: Pick<Mission, "launch" | "environment">;
  /** What the settings lead to, drawn as a thin line. */
  flight?: Flight | null;
}

const VIEWS: { value: PadView; label: string; hint: string }[] = [
  { value: "rocket", label: "Rocket", hint: "The rocket on the pad" },
  { value: "path", label: "Path", hint: "The whole path of the preview, with the wind along it" },
];

/** The camera goes to a new place only when a length has changed by a fifth or so. */
const sizeOf = (length: number): number => Math.round(4 * Math.log2(Math.max(length, 0.01)));

/** The rocket as it stands at the field before the launch: on its rail or rod, in the wind. Drawn again only for other settings, not for every progress of a run. */
export const LaunchPreview = memo(function LaunchPreview({ id, vehicle, mesh, analysis, mission, flight = null }: LaunchPreviewProps) {
  const { data: profile } = useProfile(mission.environment);
  const motors = useMemo(() => (analysis ? motorsOf(vehicle, analysis.stations) : []), [vehicle, analysis]);
  const { launch } = mission;
  const box = useMemo(() => mesh && mesh.components.length > 0 && meshBox(mesh), [mesh]);
  const size = box ? box.max.z - box.min.z : 1;
  const guide = launch.mode === "rail" ? launch.rail_length : 0;
  const attitude = useMemo(() => launchAttitude(launch.elevation_deg, launch.azimuth_deg, launch.roll_deg), [launch.elevation_deg, launch.azimuth_deg, launch.roll_deg]);
  const pose = useMemo((): RocketPose => ({ position: new Vector3(0, 0, box ? -box.min.z : 0).applyQuaternion(attitude).add(new Vector3(0, 0, launch.height)).toArray(), quaternion: attitude.toArray(), cg: 0 }), [attitude, launch.height, box]);
  const view = usePage((s) => s.padView);
  const extent = useMemo(() => (flight && view === "path" ? extentOf(flight) : null), [flight, view]);
  // A flight that starts in the air is looked at up there.
  const floor = launch.mode === "free" && !extent ? Math.max(0, launch.height - size) : 0;
  const height = extent ? Math.max(extent.max[2], size) : Math.max(size + launch.height - floor, guide);

  // The highest arrow, which has a label, is in the air that meets the rocket when it leaves the guide, or at the top of its path.
  const wind = profile ? HEIGHTS.map((share) => airAt(profile, floor + share * height)) : [];
  const last = wind.at(-1);
  const from = last?.from ?? 0;
  const upwind = heading(from);
  const { length, away } = extent ? ARROWS.path : ARROWS.rocket;
  const lengthOf = (speed: number) => (length * height * Math.min(speed, 1.6 * STRONG)) / STRONG;
  // Fins turn a rocket into the wind, so its path may lie on their side, too. They stand beyond it.
  const near = away * height + (extent ? reachOf(extent, upwind) : 0);
  const room = near + lengthOf(STRONG);
  const framing = useMemo((): Framing => {
    if (extent && flight) return framingOfPath(id, extent, heading(from).multiplyScalar(room), sideOf(flight));
    return { min: [-0.4 * height, -0.4 * height, floor], max: [0.4 * height, 0.4 * height, floor + height], from: { azimuthDeg: 128, elevationDeg: 11 }, key: `${id} ${launch.mode} ${floor} ${sizeOf(height)}` };
  }, [height, floor, id, launch.mode, extent, flight, from, room]);
  const labels = useMemo(() => (flight ? labelsOf(flight) : []), [flight]);
  const at = (distance: number, z: number): Vec3 => [upwind.x * distance, upwind.y * distance, z];
  return (
    <Viewer
      label={`${vehicle.name} before the launch`} framing={framing} imageName={`${vehicle.name} on the pad`}
      tools={flight && <Segmented label="Look at" size="sm" options={VIEWS} value={view} onChange={(padView) => usePage.setState({ padView })} />}
    >
      <LaunchSite rail={guide > 0 ? { length: guide, elevationDeg: launch.elevation_deg, azimuthDeg: launch.azimuth_deg, offset: box ? box.max.x : undefined } : undefined} />
      {mesh && <RocketModel mesh={mesh} motors={motors} pose={pose} />}
      {wind.filter((air) => air.wind > 0.05).map((air) => (
        <Arrow key={air.height} color={theme.textDim} arrow={() => ({ from: at(near + lengthOf(air.wind), air.height), vector: at(-lengthOf(air.wind), 0) })} />
      ))}
      {last && last.wind > 0.05 && (
        <SceneLabel at={() => at(near + lengthOf(last.wind) / 2, floor + 1.08 * height)}>
          {formatNumber(last.wind, 2)} m/s from {compassPoint(last.from)}
        </SceneLabel>
      )}
      {flight && <Trajectory positions={flight.channel("position")!.data} color={theme.textDim} width={1.5} />}
      <PathLabels labels={labels} />
    </Viewer>
  );
});

interface Extent {
  min: Vec3;
  max: Vec3;
}

/** How far a box around the pad reaches in a horizontal direction, m. */
const reachOf = ({ min, max }: Extent, { x, y }: Vector3): number => Math.max(x * min[0], x * max[0]) + Math.max(y * min[1], y * max[1]);

/** The whole path, seen from the side, and the arrows for the wind that start at `tails`. */
function framingOfPath(id: string, { min, max }: Extent, tails: Vector3, side: number): Framing {
  const margin = 0.05 * Math.max(max[0] - min[0], max[1] - min[1], max[2]);
  return {
    min: [Math.min(min[0], tails.x) - margin, Math.min(min[1], tails.y) - margin, 0], max: [Math.max(max[0], tails.x) + margin, Math.max(max[1], tails.y) + margin, 1.15 * max[2]],
    from: { azimuthDeg: side, elevationDeg: 7 }, key: `${id} path ${sizeOf(Math.max(max[0] - min[0], max[1] - min[1]))} ${sizeOf(max[2])}`,
  };
}

/** The top of the path and its end, with the numbers people look for there. */
function labelsOf(flight: Flight): PathLabel[] {
  return flight.events.flatMap(({ name, time, altitude }) => {
    const at = positionAt(flight, time);
    if (name === "apogee") return [{ id: name, at, text: `Apogee ${formatNumber(altitude, 3)} m` }];
    const [east, north] = at;
    return name === "landing" ? [{ id: name, at, text: `Landing ${formatNumber(Math.hypot(east, north), 3)} m ${compassPoint(azimuthOf(east, north))}` }] : [];
  });
}
