import { useMemo, useState } from "react";
import { api } from "../../../api/client";
import type { Schemas } from "../../../api/types";
import { href, navigate } from "../../../app/router";
import { formatAgo, sentence } from "../../../lib/format";
import { useRuns } from "../../../state/runs";
import { Button, DeployIcon, EmptyState, ErrorIcon, Notice, NumberField, PlayIcon, Select, StatusDot, tip, toast, useCommands, type SelectOption } from "../../../ui";
import type { Flown } from "../../fly/replay/facts";
import { hasPage } from "../../registry";
import type { Board } from "../board";
import { useChosen } from "../data";
import styles from "../deploy.module.css";
import { conditionsText, type Choice } from "./conditions";
import { FlownStates } from "./FlownStates";
import { NothingToRelease } from "./NothingToRelease";

interface RehearsalProps {
  board: Board;
  schemas: Schemas;
}

/** Flies the chosen flight with the flight computer in charge. */
export function Rehearse({ board, schemas }: RehearsalProps) {
  const { choice, rehearsal, obstacle } = useChosen(board, schemas);
  const ready = obstacle === null && choice.conditions !== null;
  useCommands([{ id: "deploy.rehearse", section: "Deploy", title: "Rehearse the flight", icon: DeployIcon, keys: "mod+enter", disabled: !ready || rehearsal.loading, run: rehearsal.start }]);
  return (
    <span {...tip(obstacle ? sentence(obstacle) : "Fly it with the flight computer in charge", { keys: obstacle ? undefined : "mod+enter" })}>
      <Button variant="primary" icon={DeployIcon} busy={rehearsal.loading} disabled={!ready} onClick={rehearsal.start}>
        Rehearse
      </Button>
    </span>
  );
}

/** One flight in which the code of the flight computer decides everything. */
export function RehearsalView({ board, schemas }: RehearsalProps) {
  const { choice, rehearsal, obstacle } = useChosen(board, schemas);
  const { data, error, loading, stale } = rehearsal;
  return (
    <div className={styles.rehearsal}>
      <ChosenFlight choice={choice} board={board} />
      {error && data && <Notice tone="danger">{sentence(error.message)}</Notice>}
      {data ? (
        <>
          <NothingToRelease vehicle={data.flown.vehicle} />
          <FlownStates flight={data.flown.flight}>{loading || stale ? <Outdated loading={loading} /> : data.conditions.n === 0 && hasPage("fly") && <Replay flown={data.flown} />}</FlownStates>
        </>
      ) : loading ? (
        <EmptyState title="Flying">The code of the flight computer decides from the ignition until the rocket lies still. That takes about ten seconds, and more the first time.</EmptyState>
      ) : error || obstacle ? (
        <EmptyState icon={ErrorIcon} title={error ? "The flight could not be computed" : "This flight cannot be rehearsed"} actions={error && <Button onClick={rehearsal.start}>Try again</Button>}>
          {sentence(error?.message ?? obstacle!)}
        </EmptyState>
      ) : (
        <EmptyState icon={DeployIcon} title="Not rehearsed yet">
          main.cpp of the flight computer is compiled for this machine and flies: it finds out by itself when the rocket has left the pad, steers, and releases the parachute when it believes to be at the top.
        </EmptyState>
      )}
    </div>
  );
}

/** Why this is not about the flight that is chosen now. */
const Outdated = ({ loading }: { loading: boolean }) => (loading ? <StatusDot tone="accent" pulse>Flying</StatusDot> : <StatusDot tone="neutral">Something else is chosen by now. Rehearse it to see what changes.</StatusDot>);

/** A rehearsal leaves no run behind. For a look in 3D it becomes one. */
function Replay({ flown: { mission, vehicle } }: { flown: Flown }) {
  const [busy, setBusy] = useState(false);
  const fly = async () => {
    setBusy(true);
    const config = { ...mission, vehicle, flights: 1 };
    await api.runs.create("flight", config).then(({ id }) => navigate("fly", [id]), (error: unknown) => toast.error("The flight could not be started", error, config));
    setBusy(false);
  };
  return (
    <Button size="sm" icon={PlayIcon} busy={busy} onClick={() => void fly()} {...tip("Flies it once more as a run of the Fly page, with everything that can be seen there")}>
      Replay it
    </Button>
  );
}

const USUAL: SelectOption<string> = { value: "", label: "As set up on the Fly page", hint: "nominal" };

/** Which flight it is, and in what weather. */
function ChosenFlight({ choice: { from, conditions, problem, choose }, board: { rocket } }: { choice: Choice; board: Board }) {
  const flights = useRuns("flight");
  const options = useMemo(
    () => [USUAL, ...flights.filter((r) => r.status === "done" || r.id === from).map((r): SelectOption<string> => ({ value: r.id, label: r.name, hint: formatAgo(r.created), group: "Flights so far" }))],
    [flights, from],
  );
  const count = conditions?.mission.flights ?? 1;
  return (
    <div className={styles.toolbar}>
      <Select size="sm" className={styles.flightChoice} aria-label="Flight" options={options} value={from} onChange={(run) => choose(run)} />
      {count > 1 && (
        <label className={styles.number}>
          Flight <NumberField size="sm" value={conditions!.n} min={0} max={count - 1} integer onChange={(n) => n !== null && choose(from, n)} /> of <span className="num">{count - 1}</span>
          <span className="dim">{conditions!.n === 0 && "nominal"}</span>
        </label>
      )}
      {conditions && (
        <span className="dim truncate" {...tip(conditionsText(conditions))}>
          {conditions.mission.vehicle.name}
          {from === "" && !rocket.open && " as it was trained on"}, {conditionsText(conditions)}
        </span>
      )}
      {problem && <span className={styles.wrong}>{sentence(problem)}</span>}
      {from === "" && rocket.open && hasPage("fly") && <a href={href("fly")}>Change</a>}
    </div>
  );
}
