import type { RunInfo } from "../../api/types";
import { RunList } from "../../domain/RunList";
import { formatNumber } from "../../lib/format";
import { resultOf } from "./data";
import { costText, percentText } from "./words";

/** Trainings of this workspace, to open or to lay their curves over those on screen. */
export function TrainingList({ run }: { run: string | null }) {
  return <RunList kind="train" noun="training" empty="None yet. Every training is kept here with its policies, its flights and its settings." selected={run} main={run} result={resultText} live />;
}

function resultText(info: RunInfo) {
  const { best, reference } = resultOf(info);
  if (!best) return "";
  return `${percentText(best.success_rate)} % held, ${reference ? costText(best.cost, reference.pid.cost) : `cost ${formatNumber(best.cost, 3)}`}`;
}
