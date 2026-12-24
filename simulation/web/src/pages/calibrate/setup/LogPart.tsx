import { useRef } from "react";
import type { LogReading } from "../../../api/types";
import { formatAgo } from "../../../lib/format";
import { Field, IconButton, NumberField, Select, UploadIcon } from "../../../ui";
import styles from "../calibrate.module.css";
import { LOG_FILES, openLog, useLogs } from "../data";
import { changeSettings, chooseLog, usePage, type LogSettings } from "../page";
import { liftoffText } from "../words";

const SECONDS = { unit: "s" };

/** Which log, and when the rocket left in it. */
export function LogPart({ log, reading, settings }: { log: string; reading: LogReading | null; settings: LogSettings }) {
  const { data: logs } = useLogs();
  const input = useRef<HTMLInputElement>(null);
  const busy = usePage((s) => s.busy);
  const { how } = settings;
  const found = reading?.liftoff;
  return (
    <div className={styles.fields}>
      <div className={styles.logChoice}>
        <Select options={(logs ?? []).map(({ id, modified, simulated }) => ({ value: id, label: id, hint: simulated ? "simulated" : formatAgo(modified) }))} value={log} onChange={(next) => chooseLog(next)} aria-label="Flight log" />
        <IconButton icon={UploadIcon} label="Open a log from a file" disabled={busy !== null} onClick={() => input.current!.click()} />
        <input
          ref={input} type="file" hidden accept={LOG_FILES.join(",")}
          onChange={(event) => {
            const [file] = event.target.files ?? [];
            event.target.value = ""; // choosing the same file again should work
            if (file) void openLog(file);
          }}
        />
      </div>
      <Field label="Liftoff, on the clock of the log" help={how.time_offset === null ? found && `Recognised by this: ${found.method}. The signals should start to change at zero.` : "Set by hand. Leave it empty to have it found again."}>
        {(id) => <NumberField id={id} nullable value={how.time_offset} meta={SECONDS} digits={6} placeholder={found ? liftoffText(found) : "not found"} onChange={(time_offset) => changeSettings(log, { how: { ...how, time_offset } })} />}
      </Field>
    </div>
  );
}
