import { useRef } from "react";
import { Page } from "@studio/ui";
import { NothingConnected, useConnected } from "@/app/NothingConnected";
import { ArmPanel } from "./ArmPanel";
import { Checklist } from "./Checklist";
import { ChecksPanel } from "./ChecksPanel";
import styles from "./preflight.module.css";
import { Summary } from "./Summary";
import { TestsPanel } from "./TestsPanel";

/** Is the rocket ready? From left to right: what the station can tell, what the board can test, what only a person sees, then arming. */
export default function PreflightPage() {
  const connected = useConnected();
  const tests = useRef<HTMLDivElement>(null);
  if (!connected) return <NothingConnected />;
  return (
    <Page title="Preflight" detail="Checks are advice. You can override each one; only what the board itself refuses keeps you from arming.">
      <div className={styles.page}>
        <Summary />
        <div className={`panes ${styles.columns}`}>
          <div className={styles.station}>
            <ChecksPanel onShowTests={() => tests.current?.querySelector("[data-first]")?.scrollIntoView({ block: "center", behavior: "smooth" })} />
            <div ref={tests} className={styles.tests}>
              <TestsPanel />
            </div>
          </div>
          <div className={styles.side}>
            <Checklist />
            <ArmPanel />
          </div>
        </div>
      </div>
    </Page>
  );
}
