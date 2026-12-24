import type { RunInfo } from "../../api/types";
import { RunList } from "../../domain/RunList";
import { costText, resultOf, successText } from "../../domain/training";
import { formatNumber } from "../../lib/format";

/** Trainings of this workspace, to open or to lay their curves over those on screen. */
export function TrainingList({ run }: { run: string | null }) {
  return <RunList kind="train" noun="training" empty="None yet. Every training is kept here with its policies, its flights and its settings." selected={run} main={run} result={resultText} live />;
}

function resultText(info: RunInfo) {
  const result = resultOf(info);
  const { best, reference } = result;
  if (!best) return "";
  return `${successText(result)}, ${reference ? costText(best.cost, reference.pid.cost) : `cost ${formatNumber(best.cost, 3)}`}`;
}
