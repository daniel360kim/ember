import { useMemo, type ComponentProps } from "react";
import type { RunInfo } from "../../../api/types";
import { resultOf, type Training } from "../../../domain/training";
import { sentence } from "../../../lib/format";
import { isActive } from "../../../state/runs";
import { EmptyState, ErrorIcon, TrainIcon } from "../../../ui";
import type { Crowd } from "./crowd";
import { Gym } from "./Gym";
import { restingCrowd } from "./resting";
import type { Shape } from "./shape";

interface StageProps extends Omit<ComponentProps<typeof Gym>, "crowd" | "shape"> {
  info: RunInfo;
  training: Training;
  crowd: Crowd | null;
  shape: Shape | null;
  /** Some flights of this training are there to be watched, as far as anybody knows. */
  recorded: boolean;
  error: Error | null;
}

/** The crowd. Until there is one, rockets that wait on their pads, or the reason why there will be nothing to see. */
export function Stage({ info, training, crowd, shape, recorded, error, iteration, ...gym }: StageProps) {
  const count = Math.min(training.snapshot_envs, training.eval_episodes);
  const waiting = useMemo(() => (shape && count > 0 ? restingCrowd(count, shape.build.cg(0)) : null), [count, shape]);
  if (error && !crowd) return <EmptyState icon={ErrorIcon} title="The flights cannot be shown">{sentence(error.message)}</EmptyState>;
  if (count === 0) return <EmptyState icon={TrainIcon} title="No flights were recorded">The number of rockets in the gym was set to 0 for this training.</EmptyState>;
  if (!recorded && !isActive(info)) {
    if (resultOf(info).best) return <EmptyState icon={TrainIcon} title="No flights were recorded" />;
    return <EmptyState icon={info.status === "failed" ? ErrorIcon : TrainIcon} title={info.status === "failed" ? "It failed before the first evaluation" : "Stopped before the first evaluation"} />;
  }
  const shown = crowd ?? waiting;
  if (!shape || !shown) return <EmptyState title="Loading the vehicle" />;
  return <Gym {...gym} crowd={shown} iteration={crowd ? iteration : null} shape={shape} />;
}
