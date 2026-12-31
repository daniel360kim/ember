import type { ReactNode } from "react";
import { Button, Page } from "@studio/ui";
import { NothingConnected, useConnected } from "@/app/NothingConnected";
import { useLink, useLive } from "@/live";
import { Chute } from "./Chute";
import { Nozzle } from "./Nozzle";
import styles from "./calibrate.module.css";

/** The guided calibration of the servos. Every step shows one thing to do, what to look at, the control for it and what comes out. */
export function Calibrate({ what, onClose }: { what: "nozzle" | "chute"; onClose: () => void }) {
  const connected = useConnected();
  const servos = useLive((s) => s.servos);
  const board = useLink((l) => `${l.source}-${l.protocol}`);
  if (!connected || !servos) return <NothingConnected />;
  // What was begun on a simulated board has nothing to say about a real one, and each mount has a calibration of its own.
  if (what === "chute") return <Chute servos={servos} draftKey={`${board}-chute`} onClose={onClose} />;
  return <Nozzle servos={servos} draftKey={`${board}-${servos.mount.kind}`} onClose={onClose} />;
}

/** Header, steps at the left, and the open step. */
export function Frame({ title, detail, steps, onClose, children }: { title: string; detail: string; steps: ReactNode; onClose: () => void; children: ReactNode }) {
  return (
    <Page title={title} detail={detail} actions={<Button onClick={onClose}>Close</Button>}>
      <div className={styles.frame}>
        {steps}
        {children}
      </div>
    </Page>
  );
}
