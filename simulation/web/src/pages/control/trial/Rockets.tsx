import { useMemo } from "react";
import { motorsOf, poseAt, RocketModel, SceneLabel, Viewer, type Framing, type RocketPose } from "../../../scene";
import type { Playback } from "../../../playback";
import type { Flight } from "../../../state/flights";
import { useVehicle, useVehicleMesh } from "../../../state/vehicle";
import { EmptyState } from "../../../ui";
import styles from "../control.module.css";
import type { Tried } from "../data";

/** Distance between two rockets, over their length. */
const APART = 0.62;
/** With more rockets there is no room for names, and the colours have to do. The table below explains them. */
const NAMED = 2;

interface RocketsProps {
  tried: readonly Tried[];
  playback: Playback;
  /** There is any. It comes from the left. */
  wind: boolean;
}

/** The rocket under each controller, side by side and held in place, so that only the attitudes differ. */
export function Rockets({ tried, playback, wind }: RocketsProps) {
  const vehicle = useVehicle((s) => s.draft)!;
  const analysis = useVehicle((s) => s.analysis);
  const { mesh, error } = useVehicleMesh();
  const motors = useMemo(() => (analysis ? motorsOf(vehicle, analysis.stations) : []), [vehicle, analysis]);
  const length = analysis?.length ?? 1;
  const cg = analysis?.cg.loaded ?? length / 2;
  const count = tried.length;
  const place = (i: number) => (i - (count - 1) / 2) * APART * length;
  const framing = useMemo((): Framing => {
    const half = ((count - 1) / 2) * APART * length + 0.32 * length;
    return { min: [-half, -0.1 * length, -0.32 * length], max: [half, 0.1 * length, 1.02 * length], from: { azimuthDeg: 180, elevationDeg: 4 }, key: `${count} ${length.toFixed(2)}` };
  }, [count, length]);
  if (!mesh || !analysis) return <EmptyState title={error ? "The shape could not be drawn" : "Loading the vehicle"}>{error}</EmptyState>;
  const poseOf = (flight: Flight, i: number) => (): RocketPose | null => {
    const pose = poseAt(flight, Math.min(playback.time, flight.duration));
    return pose && { ...pose, position: [place(i), 0, cg] };
  };
  return (
    <Viewer label="The rocket under each controller" framing={framing} playback={playback} imageName="controllers">
      {tried.map(({ drawn, flight }, i) => (
        <RocketModel key={drawn.id} mesh={mesh} motors={motors} pose={poseOf(flight, i)} />
      ))}
      {count > 1 &&
        tried.map(({ drawn }, i) => (
          <SceneLabel key={drawn.id} at={() => [place(i), 0, 1.09 * length]}>
            <span style={{ color: drawn.color }}>●</span> {count <= NAMED && drawn.name}
          </SceneLabel>
        ))}
      {wind && <span className={styles.wind}>Wind →</span>}
    </Viewer>
  );
}
