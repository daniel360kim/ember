import { useState } from "react";
import { Button, Dialog, Notice, Segmented } from "@studio/ui";
import { api, errorMessage } from "@/api/client";
import type { FlightInfo } from "@/api/types";
import { navigate } from "@/app/router";
import { clockTime } from "@/domain/format";
import { isHot } from "@/domain/phases";
import { useBoard, useLink } from "@/live";
import styles from "./flights.module.css";

const SPEEDS = [1, 2, 5, 10].map((value) => ({ value, label: `${value}×` }));

/** Plays a recording to the whole application, as if the board were sending it now. */
export function ReplayLive({ flight, onClose }: { flight: FlightInfo; onClose: () => void }) {
  const [speed, setSpeed] = useState(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const connected = useLink((l) => (l.status === "closed" || l.source === "replay" ? null : l.label));
  // After the landing the board counts as armed until it is switched off, but there is nothing left to disarm.
  const armed = useBoard((b) => isHot(b.phase) && b.phase !== "LANDED") && connected !== null;
  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.connect({ source: "replay", flight: flight.id, speed });
      onClose();
      navigate("flight");
    } catch (e) {
      setError(errorMessage(e));
      setBusy(false);
    }
  };
  return (
    <Dialog
      title="Replay as if live" width={460} onClose={onClose}
      footer={
        <>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button data-autofocus={!armed || undefined} variant={armed ? "danger" : "default"} busy={busy} onClick={() => void start()}>
            {connected ? "Disconnect and replay" : "Replay"}
          </Button>
        </>
      }
    >
      <div className={styles.replayLive}>
        <p>Every page shows this recording as if the flight computer were sending it now. A violet band marks it, and nothing can be commanded meanwhile.</p>
        {connected && (
          <Notice tone={armed ? "danger" : "warn"}>
            It takes the place of the connection: {connected} is disconnected first. {armed && "It is armed, and cannot be disarmed from here after that."}
          </Notice>
        )}
        <div className={styles.speed}>
          <span className="dim">Speed</span>
          <Segmented label="Speed" size="sm" options={SPEEDS} value={speed} onChange={setSpeed} />
          <span className="dim">
            takes <span className="num">{clockTime(flight.seconds / speed)}</span>
          </span>
        </div>
        {error && <Notice tone="danger">{error}</Notice>}
      </div>
    </Dialog>
  );
}
