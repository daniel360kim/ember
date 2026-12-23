import { useMemo, useState } from "react";
import { encodeEmb1 } from "../mock/emb1";
import { simulateFlight } from "../mock/flight";
import { analyze, meshOf, VEHICLES } from "../mock/vehicles";
import { decodeEmb1 } from "../src/api/emb1";
import type { FlightHeader } from "../src/api/types";
import { fitScale } from "../src/lib/color";
import { PlaybackBar, usePlayback } from "../src/playback";
import { Arrow, ColorBar, frameMesh,  LaunchSite, motorsOf, poseAt, RocketModel, SceneLabel, Trajectory, Viewer, type Vec3 } from "../src/scene";
import { Flight } from "../src/state/flights";
import type { VehicleMesh } from "../src/state/vehicle";
import { IconButton, Segmented, XRayIcon } from "../src/ui";
import { Block } from "./Block";

function mockMesh(id: string): VehicleMesh {
  const { components, meshes } = meshOf(VEHICLES[id]!);
  return { components: components.map((c, i) => ({ ...c, vertices: Float32Array.from(meshes[i]!.v), faces: Uint32Array.from(meshes[i]!.f) })) };
}

function mockFlight(): Flight {
  const { time, data, ...header } = simulateFlight(analyze(VEHICLES.atlas!), 0);
  return new Flight(decodeEmb1<FlightHeader>(encodeEmb1({ ...header, warnings: [], channels: Object.keys(data) }, { time, ...data }).buffer));
}

export function ScenesSection() {
  const [xray, setXray] = useState(false);
  const [selected, setSelected] = useState<string | null>("Fins");
  const [camera, setCamera] = useState<"orbit" | "follow" | "track">("follow");
  const meshes = useMemo(() => ({ atlas: mockMesh("atlas"), pathfinder: mockMesh("pathfinder") }), []);
  const flight = useMemo(mockFlight, []);
  const playback = usePlayback(0, flight.duration);
  const position = flight.channel("position")!.data;
  const speed = flight.component("speed")!;
  const scale = useMemo(() => fitScale(speed), [speed]);
  const motors = useMemo(() => motorsOf(VEHICLES.atlas!, analyze(VEHICLES.atlas!).stations), []);
  const pose = () => poseAt(flight, playback.time);
  const apogee = flight.events.find((e) => e.name === "apogee")!;
  const at = (time: number): Vec3 => poseAt(flight, time)!.position;
  return (
    <>
      <Block title="Vehicle on the pad">
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 1, height: 520 }}>
          <Viewer
            label="Pathfinder on the pad" framing={frameMesh(meshes.pathfinder)}
            tools={<IconButton icon={XRayIcon} label="X-ray" size="sm" active={xray} onClick={() => setXray(!xray)} />}
          >
            <LaunchSite rail={{ length: 1.5, elevationDeg: 90, azimuthDeg: 0 }} />
            <RocketModel mesh={meshes.pathfinder} xray={xray} selected={selected} onSelect={setSelected} />
          </Viewer>
          <Viewer label="Atlas, seen through" framing={{ min: [-0.2, -0.2, 0.1], max: [0.2, 0.2, 1.8] }}>
            <LaunchSite />
            <RocketModel mesh={meshes.atlas} xray motors={motors} pose={{ position: [0, 0, 1.2], quaternion: [0, 0, 0, 1], cg: 0.58, gimbal: [0.087, 0], thrust: 14 }} />
          </Viewer>
        </div>
        <p>Selected: {selected ?? "nothing"}</p>
      </Block>
      <Block title="Flight">
        <Segmented label="Camera" options={[{ value: "orbit", label: "Orbit" }, { value: "follow", label: "Follow" }, { value: "track", label: "Track" }]} value={camera} onChange={setCamera} />
        <div style={{ height: 560 }}>
          <Viewer label="Flight of Atlas" framing={{ min: [-0.6, -0.6, 0], max: [0.6, 0.6, 1.3], key: camera }} playback={playback} subject={() => pose()?.position ?? null} camera={camera}>
            <LaunchSite />
            <RocketModel mesh={meshes.atlas} motors={motors} pose={pose} />
            <Trajectory positions={position} values={speed} scale={scale} playback={playback} time={flight.time} />
            <Arrow color="#8A7BF0" arrow={() => { const p = pose(); return p && { from: p.position, vector: [0.6, 0.2, 0] }; }} />
            <SceneLabel at={() => at(apogee.time)}>Apogee {apogee.altitude.toFixed(0)} m</SceneLabel>
            <div style={{ position: "absolute", left: 8, bottom: 8 }}>
              <ColorBar scale={scale} label="Speed" unit={{ unit: "m/s" }} />
            </div>
          </Viewer>
        </div>
        <PlaybackBar playback={playback} events={flight.events} />
      </Block>
    </>
  );
}
