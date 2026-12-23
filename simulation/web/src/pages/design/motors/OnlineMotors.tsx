import { useMemo, useState } from "react";
import type { MotorSummary } from "../../../api/types";
import { api } from "../../../api/client";
import { useQuery } from "../../../state/query";
import { Button, DataTable, EmptyState, ErrorIcon, MotorIcon, SearchField, SearchIcon } from "../../../ui";
import type { Rest } from "./choose";
import { motorColumns } from "./columns";
import { Lift, MotorFacts } from "./MotorFacts";
import styles from "./motors.module.css";

interface OnlineMotorsProps {
  rest: Rest | null;
  chosen: MotorSummary | null;
  onChoose: (motor: MotorSummary) => void;
}

/** The catalogue of ThrustCurve.org, asked only when somebody searches. */
export function OnlineMotors({ rest, chosen, onChoose }: OnlineMotorsProps) {
  const [text, setText] = useState("");
  const [asked, setAsked] = useState("");
  const { data: found, error, loading, reload } = useQuery(asked ? `motors.online:${asked}` : null, () => api.motors.searchOnline(asked));
  const columns = useMemo(() => motorColumns(rest), [rest]);
  const search = () => {
    if (text.trim() === asked && error) reload();
    setAsked(text.trim());
  };
  return (
    <div className={styles.browser}>
      <div className={styles.list}>
        <form className={styles.search} onSubmit={(event) => (event.preventDefault(), search())}>
          <SearchField size="sm" data-autofocus placeholder="G8, G, Estes or AeroTech G" aria-label="Search ThrustCurve.org" value={text} onChange={setText} />
          <Button size="sm" type="submit" icon={SearchIcon} busy={loading} disabled={!text.trim()}>
            Search
          </Button>
        </form>
        <div className={styles.rows}>
          {error ? (
            <EmptyState icon={ErrorIcon} title={error.message.startsWith("cannot reach") ? "ThrustCurve.org cannot be reached" : "The search did not work"} actions={<Button size="sm" onClick={reload}>Try again</Button>}>
              {error.message.startsWith("cannot reach") ? "Is this computer online? The library works without a connection, and motor files can be added to it by hand." : error.message}
            </EmptyState>
          ) : !asked ? (
            <EmptyState icon={SearchIcon} title="Search the motors of every maker">
              Type a class and average thrust, a class, a maker, or a maker with either. What you download stays in the library of this workspace.
            </EmptyState>
          ) : (
            <DataTable
              label="Motors at ThrustCurve.org"
              columns={columns}
              rows={found ?? []}
              rowKey={(m) => m.id}
              selected={chosen?.id ?? null}
              onSelect={(_, motor) => onChoose(motor)}
              empty={<EmptyState title={found ? `Nothing found for ${asked}` : "Searching"}>{found && "Only motors with a thrust curve are listed."}</EmptyState>}
            />
          )}
        </div>
      </div>
      <aside className={styles.preview}>
        {chosen ? (
          <>
            <h3>
              {chosen.manufacturer} {chosen.name}
            </h3>
            <Lift rest={rest} motor={chosen} />
            <MotorFacts motor={chosen} />
            <p className={styles.hint}>The thrust curve comes with the download.</p>
          </>
        ) : (
          <EmptyState icon={MotorIcon} title="Choose a motor">Its data are shown here before it is downloaded.</EmptyState>
        )}
      </aside>
    </div>
  );
}
