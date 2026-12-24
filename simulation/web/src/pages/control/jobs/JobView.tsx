import { useState } from "react";
import { href, navigate } from "../../../app/router";
import { sentence } from "../../../lib/format";
import { useRun, useRunsStore } from "../../../state/runs";
import { Button, ControlIcon, EmptyState, ErrorIcon } from "../../../ui";
import { CompareRun } from "../compare/CompareRun";
import { TuneRun } from "../tune/TuneRun";

/** A search of gains or a comparison of controllers, by its id. */
export function JobView({ id }: { id: string }) {
  const { info, error } = useRun(id);
  // Details stay in the cache when a run is deleted; the list knows.
  const listed = useRunsStore((s) => s.runs.some((r) => r.id === id));
  const [seen, setSeen] = useState(listed ? id : null);
  if (listed && seen !== id) setSeen(id);
  const back = <Button onClick={() => navigate("control")}>Back to the controller</Button>;
  if (seen === id && !listed) return <EmptyState icon={ControlIcon} title="This run was deleted" actions={back} />;
  if (!info) {
    return (
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "This run cannot be shown" : "Loading the run"} actions={error && back}>
        {error && sentence(error.message)}
      </EmptyState>
    );
  }
  if (info.kind === "tune") return <TuneRun key={id} run={info} />;
  if (info.kind === "evaluate") return <CompareRun key={id} run={info} />;
  return (
    <EmptyState icon={ControlIcon} title={`${info.name} is not about controllers`}>
      <a href={href("runs", [id])}>Look at it among the runs</a>
    </EmptyState>
  );
}
