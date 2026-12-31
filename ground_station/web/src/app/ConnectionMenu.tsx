import { useRef, useState, type ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { plural } from "@studio/lib/format";
import { Button, ChevronDownIcon, Notice, Popover, Segmented, StatusDot, tip, toast, Toggle } from "@studio/ui";
import { api } from "../api/client";
import type { LinkInfo } from "../api/types";
import { show } from "../domain/format";
import { useBoard, useLink, useStaleness } from "../live";
import styles from "./connect.module.css";
import { LINK_WORDS, linkWords, sentence } from "./link";
import { PortList, Problem } from "./PortList";
import { useConnect, usePorts } from "./ports";
import { href } from "./router";
import { useSettings } from "./settings";
import { canSpeak } from "./useCallouts";

const PURPOSES = { serial: "Flight computer", sim: "Simulated board", replay: "Replay" } as const;

/** Closes the connection. The recording is kept. */
export async function disconnect(): Promise<void> {
  try {
    await api.disconnect();
  } catch (error) {
    toast.error("Could not disconnect", error);
  }
}

/** What is connected and whether it is alive, and everything about it behind a press. */
export function ConnectionMenu() {
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const { state, age } = useStaleness();
  const label = useLink((l) => l.label);
  const source = useLink((l) => l.source);
  const error = useLink((l) => l.error);
  const { word, about, tone: usual } = linkWords(state, source);
  const connected = state !== "closed" && state !== "off";
  const failed = state === "closed" && error !== null;
  const tone = failed ? "danger" : usual;
  const more = error && state !== "off" ? `${sentence(error)} ${failed ? "It is tried again by itself." : about}` : about;
  return (
    <>
      <button
        ref={button} type="button" className={styles.button} data-link={state} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)}
        {...(!open && tip(more))}
      >
        <span className={cx("truncate", styles.buttonLabel)}>{failed ? error : connected && label ? label : "Flight computer"}</span>
        <span className={styles.buttonState}>
          <StatusDot tone={tone} pulse={state === "waiting" || state === "lost"} />
          <strong data-tone={tone}>{word}</strong>
          {age !== null && <span className="num">{age} s</span>}
        </span>
        <ChevronDownIcon size={14} />
      </button>
      {open && (
        <Popover anchor={button.current} onClose={() => setOpen(false)} className={styles.menu}>
          <Menu onDone={() => setOpen(false)} />
        </Popover>
      )}
    </>
  );
}

function Menu({ onDone }: { onDone: () => void }) {
  const { state } = useStaleness();
  const link = useLink((l) => l);
  const ports = usePorts();
  const connect = useConnect();
  const { simFirmware, callouts, set } = useSettings();
  if (state === "off") return <Notice tone="danger">{LINK_WORDS.off.about}</Notice>;
  const connected = link !== null && link.status !== "closed";
  return (
    <>
      {connected && <Connected link={link} />}
      <div className={styles.scroll}>
        {!connected && link?.error && <Notice tone="danger">{sentence(link.error)} It is tried again by itself.</Notice>}
        <section className={styles.group}>
          <h3 className="section">Flight computers</h3>
          <PortList ports={ports} connect={connect} current={connected ? link.port : null} onDone={onDone} />
        </section>
        <section className={styles.group}>
          <h3 className="section">Without hardware</h3>
          <div className={styles.sim}>
            <Segmented
              label="Firmware of the simulated board" value={simFirmware} onChange={(firmware) => set({ simFirmware: firmware })}
              options={[
                { value: 2, label: "New firmware", hint: "Knows both nozzle mounts and keeps the calibration on the board" },
                { value: 1, label: "Old firmware", hint: "Protocol 1: only an X/Y mount, and the calibration is in its source" },
              ]}
            />
            <Button busy={connect.busy === "sim"} onClick={() => void connect.open({ source: "sim", firmware: simFirmware }).then((ok) => ok && onDone())}>
              Simulated board
            </Button>
          </div>
          <Problem of="sim" connect={connect} />
          <p className={styles.note}>
            To look at an earlier flight, open it under{" "}
            <a href={href("flights")} onClick={onDone}>
              Flights
            </a>
            .
          </p>
        </section>
      </div>
      <div className={styles.footer}>
        <Toggle checked={callouts && canSpeak()} disabled={!canSpeak()} onChange={(on) => set({ callouts: on })} label="Say aloud what happens in flight" />
      </div>
    </>
  );
}

function Connected({ link }: { link: LinkInfo }) {
  const restarts = useBoard((b) => b.restarts) ?? 0;
  const { crc, version, length } = link.errors;
  const errors = crc + version + length;
  const kinds = [crc && `${crc} damaged`, length && `${length} of a wrong length`, version && `${version} of another version`].filter(Boolean).join(", ");
  return (
    <section className={styles.connected}>
      <header>
        <div>
          <p className={cx("truncate", styles.connectedLabel)}>{link.label}</p>
          <p className="dim">
            {link.source && PURPOSES[link.source]}
            {link.port && link.source === "serial" && <span className="num"> {link.port}</span>}
            {link.protocol !== null && `, protocol ${link.protocol}`}
          </p>
        </div>
        <Button size="sm" onClick={() => void disconnect()}>
          {link.source === "replay" ? "Stop replay" : "Disconnect"}
        </Button>
      </header>
      {link.error && <Notice tone="danger">{sentence(link.error)} The port is opened again by itself as soon as it is back.</Notice>}
      <dl className={styles.facts}>
        <Fact name="Round trip" value={show(link.rtt, "trip")} />
        <Fact name="Frames" value={show(link.rate, "frames")} />
        <Fact name="Errors" value={String(errors)} warn={errors > 0} hint={errors ? `Frames that could not be read: ${kinds}` : "Every frame could be read"} />
        <Fact name="Restarts" value={String(restarts)} warn={restarts > 0} hint={restarts ? `The flight computer has started again ${plural(restarts, "time")} since the connection was made` : "The flight computer has not started again since the connection was made"} />
      </dl>
    </section>
  );
}

function Fact({ name, value, warn, hint }: { name: ReactNode; value: string; warn?: boolean; hint?: string }) {
  return (
    <div {...tip(hint)}>
      <dt>{name}</dt>
      <dd className="num" data-warn={warn || undefined}>
        {value}
      </dd>
    </div>
  );
}
