import { Button, Notice } from "../../../ui";
import type { Advice, TrainingSetup } from "./training";

interface AdviceNoticeProps {
  advice: Advice;
  training: TrainingSetup;
  onChange: (training: TrainingSetup) => void;
}

/** Something that would work better, and a button that does it. */
export const AdviceNotice = ({ advice, training, onChange }: AdviceNoticeProps) => (
  <Notice tone="warn" actions={<Button size="sm" onClick={() => onChange(advice.apply(training))}>{advice.label}</Button>}>
    {advice.text}
  </Notice>
);
