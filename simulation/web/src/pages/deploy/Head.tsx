import type { ReactNode } from "react";
import { navigate } from "../../app/router";
import { worstDifference } from "../../domain/exports";
import { sizeProblem } from "../../domain/network";
import { RunStatusLabel } from "../../domain/run";
import { SavedPolicies } from "../../domain/SavedPolicies";
import type { Checkpoint, SavedPolicy } from "../../domain/training";
import { formatNumber, NO_VALUE } from "../../lib/format";
import { isActive } from "../../state/runs";
import { Button, Readout, ReadoutRow, TrainIcon } from "../../ui";
import type { Board, Candidate } from "./board";
import { useExported, useNetwork } from "./data";
import styles from "./deploy.module.css";
import { usePage } from "./page";

function Frame({ title, state, actions, children }: { title: string; state?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <header className={styles.head}>
      <div className={styles.headTitle}>
        <h2 className="truncate">{title}</h2>
        {state}
        <div className={styles.headActions}>{actions}</div>
      </div>
      <div className={styles.headFacts}>{children}</div>
    </header>
  );
}

interface PolicyHeadProps {
  policy: Candidate;
  policies: Record<Checkpoint, SavedPolicy | null>;
  onChoose: (checkpoint: Checkpoint) => void;
}

/** Which policy it is, how well it flies, and what it takes of the board. */
export function PolicyHead({ policy, policies, onChoose }: PolicyHeadProps) {
  const { run, training, checkpoint } = policy;
  const className = usePage((s) => s.className);
  const { data: exported, stale } = useExported(policy, "cpp", className);
  const { data: network } = useNetwork(policy);
  const report = exported?.report;
  const worst = report && worstDifference(report);
  const cost = report?.cost ?? network?.header.cost ?? null;
  const big = cost && sizeProblem(cost);
  return (
    <Frame
      title={run.name}
      state={
        <>
          <RunStatusLabel run={run} />
          {isActive(run) && <span className="dim truncate">Still training: these are its policies so far</span>}
        </>
      }
      actions={
        <Button size="sm" icon={TrainIcon} onClick={() => navigate("train", [run.id], { view: "policy" })}>
          How it learned
        </Button>
      }
    >
      <SavedPolicies run={run} policies={policies} landing={training.task.type === "landing"} chosen={checkpoint} onChoose={onChoose} />
      <ReadoutRow className={styles.costs}>
        <Readout
          label="Code differs by" value={worst == null ? NO_VALUE : worst < 0.001 ? "<0.001" : formatNumber(worst, 1)} unit={worst == null ? "" : "°"}
          status={worst == null ? undefined : worst <= report!.tolerance_deg ? "ok" : "danger"} stale={stale && !report}
          hint="Largest difference between the nozzle angles of the exported code and those of the trained network, for the same readings"
        />
        <Readout label="Flash" value={formatNumber(cost && cost.flash / 1000, 3)} unit="kB" delta="of 8 MB" hint="Program memory. Estimated: 4 bytes for every constant and 3 kB of code" />
        <Readout
          label="Memory" value={formatNumber(cost && cost.ram / 1000, 3)} unit="kB" delta="of 512 kB" status={big?.memory ? "warn" : undefined}
          hint="Fast memory, to which the constants are copied. Everything else on the board needs some of it as well. Estimated"
        />
        <Readout
          label="Processor" value={formatNumber(cost && 100 * cost.load, 2)} unit="%" delta={cost ? `${formatNumber(cost.time * 1e6, 2)} µs per run` : undefined} status={big?.time ? "warn" : undefined}
          hint={cost ? `Share of the time between two runs of the network. An estimate that nobody has checked on a board: ${cost.rule}` : undefined}
        />
      </ReadoutRow>
    </Frame>
  );
}

/** The PID that is part of the firmware, with the gains it flies with here. */
export function PidHead({ board: { name, controller } }: { board: Board }) {
  return (
    <Frame title={name} actions={<Button size="sm" onClick={() => navigate("control")}>Find better gains</Button>}>
      <ReadoutRow className={styles.gains}>
        <Readout label="Kp, on tilt" value={formatNumber(controller.kp, 3)} />
        <Readout label="Ki, on its sum" value={formatNumber(controller.ki, 3)} unit="1/s" />
        <Readout label="Kd, on rate" value={formatNumber(controller.kd, 3)} unit="s" />
      </ReadoutRow>
    </Frame>
  );
}
