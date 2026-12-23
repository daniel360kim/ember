import { useMemo, useState } from "react";
import { navigate, useQueryParam, useRoute } from "../../app/router";
import { assignSlots, formatSlots, MOST_COMPARED, parseSlots, slotColors } from "../../domain/slots";
import { plural } from "../../lib/format";
import { isActive, useRuns, useRunsStore } from "../../state/runs";
import { Button, EmptyState, Page, RunsIcon, SplitPane, toast } from "../../ui";
import { CompareView } from "./CompareView";
import { RunDetail } from "./RunDetail";
import { RunList } from "./RunList";

const NO_COLORS = new Map<string, string>();

/** Every run of the workspace, one in detail or several side by side. */
export default function RunsPage() {
  const { args } = useRoute();
  const runs = useRuns();
  const loaded = useRunsStore((s) => s.loaded);
  const error = useRunsStore((s) => s.error);
  const [compared, setCompared] = useQueryParam<string>("compare", "");
  const slots = useMemo(() => parseSlots(compared), [compared]);
  const colors = useMemo(() => slotColors(slots), [slots]);
  const checked = useMemo(() => new Set(colors.keys()), [colors]);
  const [comparing, setComparing] = useState(checked.size > 1);

  const check = (ids: Set<string>) => {
    const next = assignSlots(slots, ids);
    if (!next) {
      toast.info(`Up to ${MOST_COMPARED} runs can be compared at once`);
      return;
    }
    setCompared(formatSlots(next));
    setComparing(ids.size > 1);
  };

  if (runs.length === 0) {
    return (
      <Page title="Runs">
        {loaded ? (
          <EmptyState icon={RunsIcon} title="No runs yet">
            Every flight, training, tuning and flow computation is kept here with its settings and results, also those started from a terminal.
          </EmptyState>
        ) : (
          <EmptyState title={error ? "The runs could not be loaded" : "Loading runs"}>{error}</EmptyState>
        )}
      </Page>
    );
  }
  const active = runs.filter(isActive).length;
  const selected = args[0] ?? null;
  return (
    <Page
      title="Runs"
      detail={`${plural(runs.length, "run")}${active ? `, ${active} running` : ""}`}
      actions={
        checked.size > 0 && (
          <>
            <Button size="sm" variant="quiet" onClick={() => check(new Set())}>
              Clear selection
            </Button>
            <Button size="sm" disabled={checked.size < 2} onClick={() => setComparing(!comparing)}>
              {comparing ? "Show single run" : `Compare ${plural(checked.size, "run")}`}
            </Button>
          </>
        )
      }
    >
      <SplitPane id="runs.list" size={Math.min(500, Math.round(innerWidth * 0.36))} min={360} max={760}>
        {[
          <RunList
            key="list"
            runs={runs}
            selected={comparing ? null : selected}
            onSelect={(id) => {
              setComparing(false);
              navigate("runs", [id], { compare: compared });
            }}
            checked={checked}
            onCheckedChange={check}
            colors={comparing ? colors : NO_COLORS}
          />,
          comparing && checked.size > 1 ? (
            <CompareView key="compare" slots={slots} />
          ) : selected ? (
            <RunDetail key={selected} id={selected} />
          ) : (
            <EmptyState key="none" icon={RunsIcon} title="Choose a run">
              Its metrics, log, settings and files show up here. Tick several to compare them.
            </EmptyState>
          ),
        ]}
      </SplitPane>
    </Page>
  );
}
