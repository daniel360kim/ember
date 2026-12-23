import { useMemo } from "react";
import { axisLabel, Histogram, LineChart, ScatterChart, useChartSync } from "../src/charts";
import { fitScale } from "../src/lib/color";
import { PlaybackBar, usePlayback } from "../src/playback";
import { Block } from "./Block";
import { random } from "../mock/random";
import { sweep } from "../mock/aero";
import { simulateFlight } from "../mock/flight";
import { analyze, VEHICLES } from "../mock/vehicles";

const deg = { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI };

const LIMITS = [{ y: (5 * Math.PI) / 180, label: "limit 5°", unit: deg }];

export function ChartsSection() {
  const flight = useMemo(() => simulateFlight(analyze(VEHICLES.atlas!), 0), []);
  const playback = usePlayback(0, flight.time.at(-1)!);
  const sync = useChartSync();
  const column = (name: string, size = 1, i = 0) => Float32Array.from({ length: flight.time.length }, (_, k) => flight.data[name]![0][k * size + i]!);
  const markers = useMemo(() => flight.events.map((e) => ({ x: e.time, label: e.name.replace("_", " ") })), [flight]);
  const gimbal = useMemo(() => [
    { id: "x", label: "x", y: column("gimbal", 2, 0), unit: deg },
    { id: "y", label: "y", y: column("gimbal", 2, 1), unit: deg },
    { id: "cx", label: "x command", y: column("gimbal_command", 2, 0), unit: deg, dashed: true, color: "#009FD6" },
    { id: "thrust", label: "thrust", y: column("thrust"), unit: { unit: "N" }, color: "#FF7A2E" },
  ], [flight]);
  const altitude = useMemo(() => {
    const y = column("altitude");
    return [{ id: "altitude", label: "median", y, unit: { unit: "m" }, band: { low: y.map((v) => v * 0.9), high: y.map((v) => v * 1.07), label: "5 to 95 %" } }];
  }, [flight]);
  const losses = useMemo(() => {
    const r = random(3);
    const curve = (n: number, pace: number) => ({ x: Array.from({ length: n }, (_, i) => i * 2.5), y: Array.from({ length: n }, (_, i) => 5 * Math.exp(-i / pace) + 0.02 * Math.exp(r.normal() * 0.3)) });
    return [{ id: "a", label: "shac baseline", ...curve(120, 15) }, { id: "b", label: "ppo 512 envs", ...curve(200, 40) }, { id: "c", label: "bptt", ...curve(80, 9) }];
  }, []);
  const cloud = useMemo(() => {
    const r = random(9);
    const make = (n: number, dx: number) => ({ x: Float32Array.from({ length: n }, () => dx + 18 * r.normal()), y: Float32Array.from({ length: n }, () => 9 * r.normal()) });
    const landed = make(180, 20);
    return { landed, lost: make(14, -10), value: landed.x.map((v, i) => Math.hypot(v, landed.y[i]!)), apogee: Float32Array.from({ length: 500 }, () => 412 + 11 * r.normal()) };
  }, []);
  const drag = useMemo(() => {
    const { mach, series } = sweep(VEHICLES.atlas!, Array.from({ length: 60 }, (_, i) => 0.05 + 0.025 * i), [0], 0, false);
    const [friction, total] = [series.ca_friction, series.ca].map((rows) => rows.map((row) => row[0]!));
    const tunnel = [4, 14, 26, 34, 40, 50];
    return {
      mach,
      series: [
        { id: "friction", label: "Friction", y: friction!, above: mach.map(() => 0), color: "#1C6A8C" },
        { id: "rest", label: "Pressure and base", y: total!.map((v, i) => v - friction![i]!), above: friction!, color: "#A9CBD8" },
        { id: "tunnel", label: "Wind tunnel", kind: "points" as const, x: tunnel.map((i) => mach[i]!), y: tunnel.map((i) => 1.04 * total![i]!) },
      ],
    };
  }, []);
  const circle = Array.from({ length: 73 }, (_, i) => (i * Math.PI) / 36);
  return (
    <>
      <Block title="Time histories with playback, events, two units">
        <PlaybackBar playback={playback} events={flight.events} />
        <LineChart title="Nozzle deflection" x={flight.time} xLabel="Time (s)" series={gimbal} height={330} markers={markers} limits={LIMITS} sync={sync} playback={playback} />
        <LineChart title="Altitude" x={flight.time} xLabel="Time (s)" series={altitude} sync={sync} playback={playback} markers={markers} />
      </Block>
      <Block title="Series with their own x, logarithmic">
        <LineChart title="Loss" x={[]} xLabel="Iteration" yLog series={losses} />
      </Block>
      <Block title="Stacked parts, and samples as points">
        <LineChart title="Drag coefficient" x={drag.mach} xLabel="Mach number" series={drag.series} yRange={[0, null]} />
      </Block>
      <Block title="Distribution and scatter">
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          <Histogram title="Apogee" label="Apogee" unit={{ unit: "m" }} values={cloud.apogee} markers={[{ x: 412, label: "nominal" }]} height={300} />
          <ScatterChart
            title="Landing points" height={300} equal xLabel={axisLabel("East", { unit: "m" })} yLabel={axisLabel("North", { unit: "m" })}
            groups={[{ id: "ok", label: "Landed", ...cloud.landed }, { id: "lost", label: "Lost control", ...cloud.lost, marker: "cross" }]}
            curves={[{ label: "2 sigma", x: circle.map((a) => 20 + 36 * Math.cos(a)), y: circle.map((a) => 18 * Math.sin(a)), dashed: true }]}
          />
          <ScatterChart
            title="Coloured by distance" height={260} xLabel="East (m)" yLabel="North (m)"
            groups={[{ id: "ok", label: "Landed", ...cloud.landed, value: { data: cloud.value, scale: fitScale(cloud.value), label: "Distance (m)" } }]}
          />
          <LineChart title="Nothing here" x={[]} xLabel="Time (s)" series={[]} height={260} />
        </div>
      </Block>
    </>
  );
}
