import { useEffect, useMemo, useRef, type ReactNode } from "react";
import { BufferGeometry, Float32BufferAttribute, LineBasicMaterial, LineSegments, Quaternion } from "three";
import { cx } from "@studio/lib/dom";
import { theme } from "@studio/lib/theme";
import type { Playback } from "@studio/playback";
import { bodyToWorld, type RocketPose, type Vec3 } from "@studio/scene/frames";
import { LaunchSite } from "@studio/scene/LaunchSite";
import type { MotorPlacement } from "@studio/scene/motors";
import { RocketModel } from "@studio/scene/RocketModel";
import { SceneLabel } from "@studio/scene/SceneLabel";
import { useSceneFrame, useSceneObject, useSceneView, Viewer, type Framing } from "@studio/scene/Viewer";
import { useNewest, useStaleness } from "../live";
import { clock, tables } from "../live/store";
import type { Columns } from "../live/table";
import { useFlightRow } from "./flight";
import { Level } from "./Level";
import { MOTOR, ROCKET, rocketMesh } from "./mesh";
import { rocketPose, type RocketMode } from "./pose";
import styles from "./rocket.module.css";

/** The live tables, or a recorded flight with the clock that it is played by. */
export type RocketSource = "live" | { flight: Columns; playback: Playback };

interface RocketViewProps {
  source: RocketSource;
  mode?: RocketMode;
  /** Buttons in the corner of the picture. */
  tools?: ReactNode;
  className?: string;
  /** Laid over the picture. */
  children?: ReactNode;
}

const MOTORS: MotorPlacement[] = [{ name: MOTOR, stage: 0, pivot: ROCKET.pivot, positions: [[0, 0]] }];
const FRAMING: Framing = { min: [-0.36, -0.36, 0], max: [0.36, 0.36, 1.12], from: { azimuthDeg: 150, elevationDeg: 9 }, key: "rocket" };

let webgl: boolean | null = null;
/** Whether this browser can draw in 3D, found out once. */
function canDraw(): boolean {
  if (webgl === null) {
    const context = document.createElement("canvas").getContext("webgl2");
    webgl = context !== null;
    context?.getExtension("WEBGL_lose_context")?.loseContext();
  }
  return webgl;
}

/** The rocket in 3D as it is now, or as it was at a moment of a recorded flight. */
export function RocketView({ source, mode = "auto", tools, className, children }: RocketViewProps) {
  const mesh = useMemo(rocketMesh, []);
  const live = source === "live";
  const pose = () => (live ? rocketPose(tables.fast, clock.at(performance.now()), mode) : rocketPose(source.flight, source.playback.time, mode));
  if (!canDraw()) return <Flat source={source} />;
  return (
    <div className={cx(styles.view, className)}>
      <div className={cx(styles.picture, live && "live-picture")}>
        <Scene mesh={mesh} read={pose} live={live} playback={live ? undefined : source.playback} tools={tools}>
          {children}
        </Scene>
      </div>
      {live && <Nothing />}
    </div>
  );
}

/** In place of a picture that would be old. */
function Nothing() {
  const { gone } = useStaleness();
  return gone && <p className={styles.nothing}>Nothing is heard from the rocket</p>;
}

interface SceneProps {
  mesh: ReturnType<typeof rocketMesh>;
  read: () => RocketPose | null;
  live: boolean;
  playback?: Playback;
  tools?: ReactNode;
  children?: ReactNode;
}

function Scene({ mesh, read, live, playback, tools, children }: SceneProps) {
  /** What is on screen. Everything in one frame has to be about the same moment. */
  const shown = useRef<RocketPose | null>(null);
  const middle = (): Vec3 | null => {
    shown.current = read() ?? shown.current;
    return shown.current && bodyToWorld(shown.current, [0, 0, 0.52 * ROCKET.length]).toArray();
  };
  return (
    <Viewer label="The rocket" framing={FRAMING} playback={playback} camera="follow" subject={middle} tools={tools} imageName="ember rocket">
      <LaunchSite figure={false} />
      <RocketModel mesh={mesh} motors={MOTORS} pose={() => shown.current} />
      <Axes pose={() => shown.current} />
      {live && <Mover read={read} shown={() => shown.current} />}
      {children}
    </Viewer>
  );
}

/** Turns smaller than this, rad, and moves smaller than this, m, cannot be seen. */
const TURN = 0.0008;
const MOVE = 0.0015;

function differs(a: RocketPose, b: RocketPose): boolean {
  return (
    new Quaternion(...a.quaternion).angleTo(new Quaternion(...b.quaternion)) > TURN ||
    Math.abs(a.position[2] - b.position[2]) > MOVE ||
    Math.abs(a.gimbal![0] - b.gimbal![0]) > 2 * TURN ||
    Math.abs(a.gimbal![1] - b.gimbal![1]) > 2 * TURN ||
    a.thrust !== b.thrust
  );
}

/** Asks for a picture whenever the rocket has moved. One that stands still costs next to nothing. */
function Mover({ read, shown }: { read: () => RocketPose | null; shown: () => RocketPose | null }) {
  const view = useSceneView();
  const latest = useRef({ read, shown });
  useEffect(() => void (latest.current = { read, shown }));
  useEffect(() => {
    let frame = 0;
    const look = () => {
      frame = requestAnimationFrame(look);
      const [next, now] = [latest.current.read(), latest.current.shown()];
      if (next && (!now || differs(next, now))) view.invalidate();
    };
    frame = requestAnimationFrame(look);
    return () => cancelAnimationFrame(frame);
  }, [view]);
  return null;
}

const REACH = 0.17;
const FOOT = 0.3;

/** Body axes +X and +Y as short lines with their names, as on the pictures of the level and the nozzle. */
function Axes({ pose }: { pose: () => RocketPose | null }) {
  const lines = useSceneObject(() => {
    const { radius: r } = ROCKET;
    const geometry = new BufferGeometry().setAttribute("position", new Float32BufferAttribute([r, 0, FOOT, REACH, 0, FOOT, 0, r, FOOT, 0, REACH, FOOT], 3));
    return new LineSegments(geometry, new LineBasicMaterial({ color: theme.textDim }));
  }, []);
  useSceneFrame(() => {
    const now = pose();
    if (!lines) return;
    lines.visible = now !== null;
    if (!now) return;
    lines.position.set(...bodyToWorld(now, [0, 0, 0]).toArray());
    lines.quaternion.set(...now.quaternion);
  });
  const tip = (x: number, y: number) => () => {
    const now = pose();
    return now && bodyToWorld(now, [x, y, FOOT]).toArray();
  };
  return (
    <>
      <SceneLabel at={tip(REACH + 0.03, 0)}>+X</SceneLabel>
      <SceneLabel at={tip(0, REACH + 0.03)}>+Y</SceneLabel>
    </>
  );
}

/** Without WebGL the level says the same. */
function Flat({ source }: { source: RocketSource }) {
  return (
    <div className={styles.flat} data-recorded={source === "live" ? undefined : true}>
      {source === "live" ? <LiveLevel /> : <FlightLevel {...source} />}
      <p>3D views need WebGL. Turning on hardware acceleration in the settings of the browser usually helps.</p>
    </div>
  );
}

function LiveLevel() {
  const lean = useNewest("fast", (row): [number, number] => [row.lean_x, row.lean_y], 20);
  return <Level lean={lean} size={240} reading />;
}

function FlightLevel({ flight, playback }: { flight: Columns; playback: Playback }) {
  const lean = useFlightRow(flight, playback, (row) => [row("lean_x"), row("lean_y")] as [number, number]);
  return <Level lean={lean} size={240} reading />;
}
