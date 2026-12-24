import { useEffect, useState } from "react";
import type { RunInfo } from "../api/types";
import { formatDuration, sentence } from "../lib/format";
import { Progress } from "../ui/Status";
import { runDuration, timeLeft } from "./run";
import styles from "./runprogress.module.css";

/** How far a job is, what it is doing, and how much longer it takes at this pace. */
export function RunProgress({ run }: { run: RunInfo }) {
  const now = useNow();
  const left = timeLeft(run, now);
  return (
    <div className={styles.progress}>
      <Progress value={run.status === "queued" ? null : run.progress} label="Progress" />
      <div>
        <span className="truncate">{run.progress_text ? sentence(run.progress_text) : run.status === "queued" ? "Waiting for another job to finish" : "Working"}</span>
        <span className={`num ${styles.time}`}>
          {formatDuration(runDuration(run, now))}
          {left !== null && `, about ${formatDuration(left)} left`}
        </span>
      </div>
    </div>
  );
}

function useNow(): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  return now;
}
