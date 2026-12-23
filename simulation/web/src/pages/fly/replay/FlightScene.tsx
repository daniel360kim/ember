import { useMemo, useRef, type ReactNode } from "react";
import { Mesh, MeshBasicMaterial, SphereGeometry } from "three";
import type { Analysis } from "../../../api/types";
import { fitScale, type ColorScale } from "../../../lib/color";
import { formatNumber } from "../../../lib/format";
import { interpolate, locate } from "../../../lib/sample";
import { theme } from "../../../lib/theme";
import type { Playback } from "../../../playback";
import { Arrow, CameraMount, LaunchSite, meshBox, poseAt, RocketModel, SceneLabel, Trajectory, useSceneFrame, useSceneObject, Viewer, type Vec3 } from "../../../scene";
import type { Flight } from "../../../state/flights";
import type { VehicleMesh } from "../../../state/vehicle";
import { usePage } from "../page";
import { Canopies } from "./Canopies";
import { framingOf, fromThePad, onBoard, subjectAt, type Subject } from "./cameras";
import { magnitudes, type Drawn } from "./charts";
import { readAt, type FlightFacts, type Flown } from "./facts";
import { WindSpeed } from "./Instruments";
import type { LogEntry } from "./log";
import { extentOf, sideOf, windOnTheWay } from "./path";
import { PathLabels, type PathLabel } from "./PathLabels";
import { canopiesOf, stacksOf } from "./stacks";

interface FlightSceneProps {
  /** Identifies the flight; the camera starts afresh with another one. */
  id: string;
  flown: Flown;
  facts: FlightFacts;
  log: readonly LogEntry[];
  mesh: VehicleMesh;
  analysis: Analysis;
  playback: Playback;
  /** Flights it is compared with. */
  others: readonly Drawn[];
  /** Its colour while there are others; else the path shows a quantity. */
  color: string | null;
  /** The channel for that. */
  quantity: string;
  tools: ReactNode;
  /** Laid over the picture. */
  children: (scale: ColorScale | null) => ReactNode;
}

/** The flight at the time of the playback: the rocket, what it does, and where it has been. */
export function FlightScene({ id, flown, facts, log, mesh, analysis, playback, others, color, quantity, tools, children }: FlightSceneProps) {
  const { flight, vehicle, mission } = flown;
  const mode = usePage((s) => s.camera);
  const stacks = useMemo(() => stacksOf(mesh, vehicle, analysis.stations, flight.events), [mesh, vehicle, analysis, flight]);
  const canopies = useMemo(() => canopiesOf(vehicle, analysis.stations, flight.events, stacks), [vehicle, analysis, flight, stacks]);
  const extent = useMemo(() => extentOf(flight), [flight]);
  const side = useMemo(() => sideOf(flight), [flight]);
  const values = useMemo(() => (color ? null : (magnitudes(flight, quantity) ?? magnitudes(flight, "speed"))), [flight, quantity, color]);
  const scale = useMemo(() => values && fitScale(values), [values]);
  const labels = useMemo(() => pathLabels(flight, log), [flight, log]);
  const { length } = analysis;
  const radius = analysis.diameter / 2;
  const pose = () => poseAt(flight, playback.time);
  const subject = () => subjectAt(flight, canopies, length, playback.time);
  const framing = framingOf(mode, { subject, extent, side, key: id });
  const position = flight.channel("position")!.data;
  const { launch } = mission;
  return (
    <Viewer label={`Flight of ${vehicle.name}`} framing={framing} playback={playback} camera={mode === "follow" ? "follow" : "orbit"} subject={() => subject()?.middle ?? null} tools={tools} imageName={`${vehicle.name} flight`}>
      <LaunchSite rail={launch.mode === "rail" ? { length: launch.rail_length, elevationDeg: launch.elevation_deg, azimuthDeg: launch.azimuth_deg, offset: meshBox(mesh).max.x } : undefined} />
      {stacks.map((stack) => (
        <RocketModel key={stack.from} mesh={stack.mesh} motors={stack.motors} pose={() => (playback.time >= stack.from && playback.time < stack.to ? pose() : null)} />
      ))}
      <Canopies flight={flight} canopies={canopies} playback={playback} />
      <Trajectory positions={position} time={flight.time} playback={playback} values={values ?? undefined} scale={scale ?? undefined} color={color ?? undefined} />
      <Dot flight={flight} playback={playback} color={color ?? theme.text} length={length} />
      {others.map((other) => (
        <Trajectory key={`path ${other.id}`} positions={other.flight.channel("position")!.data} time={other.flight.time} playback={playback} color={other.color} width={2} />
      ))}
      {others.map((other) => (
        <Dot key={other.id} flight={other.flight} playback={playback} color={other.color} length={0} />
      ))}
      {mode === "free" ? <WindAlongPath flight={flight} apogee={facts.apogee} height={extent.max[2]} /> : <WindHere flight={flight} playback={playback} subject={subject} />}
      <PathLabels labels={labels} />
      {mode === "follow" && <StepBack subject={subject} />}
      {mode === "pad" && <CameraMount pose={() => { const now = subject(); return now && fromThePad(now, length, side, extent.max[2]); }} />}
      {mode === "onboard" && <CameraMount pose={() => { const now = pose(); return now && onBoard(now, length, radius); }} />}
      {children(scale)}
    </Viewer>
  );
}

/** Moves the camera back while a canopy opens and nearer again when time runs backwards, by the same factor for any distance that the user has chosen. */
function StepBack({ subject }: { subject: () => Subject | null }) {
  const size = useRef(subject()?.size ?? 0);
  useSceneFrame(({ camera, controls }) => {
    const now = subject()?.size;
    if (!now) return;
    if (size.current > 0) camera.position.sub(controls.target).multiplyScalar(now / size.current).add(controls.target);
    size.current = now;
  }, "camera");
  return null;
}

const positionAt = (flight: Flight, time: number): Vec3 => interpolate(flight.channel("position")!.data, 3, locate(flight.time, time)) as Vec3;

const pathLabels = (flight: Flight, log: readonly LogEntry[]): PathLabel[] =>
  log.filter((entry) => entry.marked).map((entry) => ({ id: entry.id, at: positionAt(flight, entry.time), text: entry.title === "Apogee" ? `Apogee ${formatNumber(entry.altitude, 3)} m` : entry.title }));

/** A dot where the rocket is, of the same size on the screen from any distance. From nearby the rocket itself is seen instead. */
function Dot({ flight, playback, color, length }: { flight: Flight; playback: Playback; color: string; length: number }) {
  const dot = useSceneObject(() => new Mesh(new SphereGeometry(1, 16, 12), new MeshBasicMaterial({ color })), [color]);
  useSceneFrame(({ camera }) => {
    if (!dot) return;
    dot.position.set(...positionAt(flight, playback.time));
    const radius = 0.009 * camera.position.distanceTo(dot.position) * Math.tan((camera.fov * Math.PI) / 360) * 2;
    dot.visible = length < 3 * radius;
    dot.scale.setScalar(radius);
  });
  return null;
}

// --- wind -----------------------------------------------------------------------------------------

/** Below this, m/s, an arrow would have no direction to speak of. */
const CALM = 0.3;

/** Arrows that end on the path, for the wind met on the way up. */
function WindAlongPath({ flight, apogee, height }: { flight: Flight; apogee: number | null; height: number }) {
  const samples = useMemo(() => windOnTheWay(flight, apogee).filter(({ wind }) => Math.hypot(...wind) > CALM), [flight, apogee]);
  const strongest = Math.max(3, ...samples.map(({ wind }) => Math.hypot(...wind)));
  return samples.map(({ at, wind }, i) => {
    const vector = wind.map((v) => (0.13 * height * v) / strongest) as Vec3;
    const from = at.map((v, k) => v - vector[k]!) as Vec3;
    return <Arrow key={i} color={theme.textDim} weight={0.8} arrow={() => ({ from, vector })} />;
  });
}

/** Length of the arrow at the rocket per m/s, over the size of what is in the picture. */
const REACH = 0.07;

/** The wind at the rocket right now, gusts included, as an arrow that points at it. */
function WindHere({ flight, playback, subject }: { flight: Flight; playback: Playback; subject: () => Subject | null }) {
  const read = () => {
    const wind = [0, 1, 2].map((k) => readAt(flight, "wind", playback.time, k)) as Vec3;
    const speed = Math.hypot(...wind);
    const size = subject()?.size;
    if (!(speed > CALM) || !size) return null;
    const at = positionAt(flight, playback.time);
    const upwind = (distance: number) => at.map((v, k) => v - (wind[k]! / speed) * distance * size) as Vec3;
    const length = Math.min(Math.max(REACH * speed, 0.14), 0.8);
    // Its tip stays clear of the airframe, and the text of its tail.
    return { from: upwind(0.16 + length), vector: wind.map((v) => (v / speed) * length * size) as Vec3, label: upwind(0.29 + length) };
  };
  return (
    <>
      <Arrow color={theme.textDim} arrow={read} />
      <SceneLabel at={() => read()?.label ?? null}>
        <WindSpeed flight={flight} playback={playback} />
      </SceneLabel>
    </>
  );
}
