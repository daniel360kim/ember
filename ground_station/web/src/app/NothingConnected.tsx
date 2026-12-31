import { useEffect, type ReactNode } from "react";
import { create } from "zustand";
import { Button, Notice, StatusDot } from "@studio/ui";
import { useLink, useStaleness } from "../live";
import styles from "./connect.module.css";
import { disconnect } from "./ConnectionMenu";
import { LINK_WORDS, sentence } from "./link";
import { PortList, Problem } from "./PortList";
import { useConnect, usePorts } from "./ports";
import { href } from "./router";
import { useSettings } from "./settings";

/** Whether there is anything to show about a board, live or old. A page shows `NothingConnected` otherwise. */
export const useConnected = (): boolean => {
  const { state } = useStaleness();
  return state === "live" || state === "stale" || state === "lost";
};

/** Counts the pages that say themselves why nothing is connected. The strip above them need not repeat it. */
export const usePageExplains = create(() => ({ pages: 0 }));

/** What a page shows while no flight computer is connected: how to get one. */
export function NothingConnected() {
  const { state } = useStaleness();
  const label = useLink((l) => l.label);
  const ended = useLink((l) => l.source === "replay" && l.status === "closed");
  useEffect(() => {
    const count = (by: number) => usePageExplains.setState((s) => ({ pages: s.pages + by }));
    count(1);
    return () => count(-1);
  }, []);
  if (state === "off") {
    return (
      <Frame title="The ground station program is not running">
        <p>
          Start it again with <code>ember-gs</code>. This page reconnects by itself, and nothing that was recorded is lost.
        </p>
      </Frame>
    );
  }
  if (state === "waiting") {
    return (
      <Frame title={label ? `Waiting for ${label}` : "Waiting for the ground station program"}>
        <p>
          {label
            ? "The port is open, but nothing has arrived yet. Check that this is the flight computer, that it has power, and that the flight firmware is on it."
            : "This takes a moment."}
        </p>
        <StatusDot tone="warn" pulse>
          {LINK_WORDS.waiting.word}
        </StatusDot>
        {label && <Button onClick={() => void disconnect()}>Choose another port</Button>}
      </Frame>
    );
  }
  if (ended) {
    return (
      <Frame title="The replay is over">
        <p>The recording has been played to its end. Under Flights you can go through it at your own pace, or play it again.</p>
        <div className={styles.instead}>
          <Button onClick={() => void disconnect()}>Close it</Button>
          <a href={href("flights")}>Open Flights</a>
        </div>
      </Frame>
    );
  }
  return <Choose />;
}

function Choose() {
  const ports = usePorts();
  const connect = useConnect();
  const error = useLink((l) => l.error);
  const { simFirmware } = useSettings();
  return (
    <Frame title={error ? "The flight computer cannot be opened" : "No flight computer connected"}>
      {error ? (
        <Notice tone="danger">{sentence(error)} It is tried again by itself.</Notice>
      ) : (
        ports?.some((p) => p.board) && <p>It is plugged in. Connect to it here.</p>
      )}
      <div className={styles.choice}>
        <PortList ports={ports} connect={connect} />
      </div>
      {ports?.every((p) => !p.board) && <p>It is plugged in and does not appear? Many USB cables only charge. Try another one, or another port.</p>}
      <div className={styles.instead}>
        <Button busy={connect.busy === "sim"} onClick={() => void connect.open({ source: "sim", firmware: simFirmware })}>
          Use the simulated board
        </Button>
        <a href={href("flights")}>Look at earlier flights</a>
      </div>
      <Problem of="sim" connect={connect} />
    </Frame>
  );
}

function Frame({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className={styles.nothing}>
      <div className={styles.nothingBody}>
        <h2>{title}</h2>
        {children}
      </div>
    </div>
  );
}
