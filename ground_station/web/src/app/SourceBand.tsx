import { useState } from "react";
import { cx } from "@studio/lib/dom";
import { Button, Progress, toast } from "@studio/ui";
import { api } from "../api/client";
import { clockTime } from "../domain/format";
import { useLink } from "../live";
import styles from "./band.module.css";
import { disconnect } from "./ConnectionMenu";
import { href } from "./router";
import { SimPanel } from "./SimPanel";

/** Marks data that does not come from a rocket, on every page. */
export function SourceBand() {
  // A replay that has come to its end is closed, but what it has left on the pages is still not of a rocket.
  const source = useLink((l) => (l.status === "closed" && l.source !== "replay" ? null : l.source));
  const [controls, setControls] = useState(false);
  if (source === "replay") return <ReplayBand />;
  if (source !== "sim") return null;
  return (
    <>
      <div className={styles.band} role="status">
        <strong>Simulated board</strong>
        <span className={cx("truncate", styles.about)}>No real rocket is connected. Everything can be tried here.</span>
        <Button size="sm" className={styles.action} aria-expanded={controls} onClick={() => setControls(!controls)}>
          {controls ? "Close the controls" : "Launch, lean, break"}
        </Button>
      </div>
      {controls && <SimPanel onClose={() => setControls(false)} />}
    </>
  );
}

function ReplayBand() {
  const label = useLink((l) => l.label);
  const flight = useLink((l) => l.flight);
  const over = useLink((l) => l.status === "closed");
  const [busy, setBusy] = useState(false);
  const again = async () => {
    setBusy(true);
    try {
      await api.connect({ source: "replay", flight: flight!, speed: 1 });
    } catch (error) {
      toast.error("The recording cannot be played", error);
    } finally {
      setBusy(false);
    }
  };
  const progress = useLink(
    ({ progress: p }) => p && { share: Math.round((1000 * p.time) / (p.duration || 1)) / 1000, time: clockTime(p.time), duration: clockTime(p.duration) },
  );
  return (
    <div className={styles.band} role="status">
      <strong>{over ? "Replay, over" : "Replay"}</strong>
      <span className={cx("truncate", styles.about)}>{label}</span>
      {progress && (
        <span className={styles.progress}>
          <span className="num">{progress.time}</span>
          <Progress value={progress.share} label="Progress of the replay" />
          <span className="num">{progress.duration}</span>
        </span>
      )}
      <a href={href("flights")} className={styles.bandLink}>
        All flights
      </a>
      {over && flight && (
        <Button size="sm" className={styles.action} busy={busy} onClick={() => void again()}>
          Play again
        </Button>
      )}
      <Button size="sm" className={styles.action} onClick={() => void disconnect()}>
        {over ? "Close it" : "Stop replay"}
      </Button>
    </div>
  );
}
