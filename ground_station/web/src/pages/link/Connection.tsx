import type { ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { Notice, Panel, StatusDot } from "@studio/ui";
import type { LinkInfo } from "@/api/types";
import { linkWords } from "@/app/link";
import { clockTime, show } from "@/domain/format";
import { useBoard, useLink, useLive, useStaleness } from "@/live";
import { NO_DAMAGE, useRecentDamage, type Damage } from "./damage";
import styles from "./link.module.css";
import { Radio } from "./Radio";

const SOURCES = { serial: "Flight computer", sim: "Simulated board", replay: "Recording that is replayed" } as const;

const firmwareOf = (protocol: number | null): string =>
  protocol === null ? "Not known yet" : protocol === 1 ? "Protocol 1, the released firmware. It keeps no calibration." : `Protocol ${protocol}. It keeps the calibration and the kind of mount.`;

/** The state of the connection in words and numbers. */
export function Connection() {
  const { state } = useStaleness();
  const link = useLink((l) => ({ source: l.source, label: l.label, port: l.port, error: l.error, protocol: l.protocol, progress: l.progress }));
  const { word, tone, about } = linkWords(state, link?.source);
  const known = link !== null && state !== "off" && link.label !== "";
  return (
    <Panel title="Connection" className={styles.connection}>
      <section>
        <p className={styles.state}>
          <StatusDot tone={tone} pulse={state === "waiting" || state === "lost"} />
          <strong data-tone={tone}>{word}</strong>
        </p>
        <p className="dim">{state === "closed" ? "Choose a flight computer in the top bar." : about}</p>
        {link?.error && state !== "off" && (
          <div className={styles.error}>
            <Notice tone={state === "lost" ? "danger" : "warn"}>{link.error}</Notice>
          </div>
        )}
        {known && (
          <dl className={styles.facts}>
            <Fact name="Source">{link.source ? SOURCES[link.source] : link.label}</Fact>
            {link.source === "replay" && <Fact name="Name">{link.label}</Fact>}
            {link.port && <Fact name="Port"><span className="num">{link.port}</span></Fact>}
            {link.progress && <Fact name="Time"><span className="num">{clockTime(link.progress.time)} of {clockTime(link.progress.duration)}</span></Fact>}
            {state !== "closed" && <Fact name="Firmware">{firmwareOf(link.protocol)}</Fact>}
          </dl>
        )}
      </section>
      <Numbers />
      <DamageReport />
      <Radio />
    </Panel>
  );
}

const Fact = ({ name, children }: { name: string; children: ReactNode }) => (
  <div>
    <dt>{name}</dt>
    <dd>{children}</dd>
  </div>
);

function Numbers() {
  const { state, age } = useStaleness();
  const rate = useLink((l) => l.rate);
  const since = useLink((l) => l.age);
  const trip = useLink((l) => l.rtt);
  const loop = useBoard((b) => b.loop);
  // The station knows how long is too long.
  const late = useLive((s) => s.checks.auto.find((check) => check.id === "loop" && check.status === "warn")?.detail);
  return (
    <section className={styles.numbers}>
      <Figure name="Telemetry" value={show(rate, "frames")} about="The board sends 50 a second over USB" />
      {/* How long ago it was matters most when nothing comes any more. */}
      <Figure name="Last message" value={show(state === "closed" ? null : (age ?? since), "seconds")} still about="Time since anything arrived" />
      <Figure name="Round trip" value={show(trip, "trip")} about="A ping and its answer, every two seconds" />
      <Figure name="Main loop" value={show(loop, "loop")} about={late ?? "Longest pass in the last second"} warn={Boolean(late)} />
    </section>
  );
}

interface FigureProps {
  name: string;
  value: string;
  /** What it means, or what is wrong with it. */
  about: string;
  warn?: boolean;
  /** Stays when the board is gone. */
  still?: boolean;
}

const Figure = ({ name, value, about, warn = false, still = false }: FigureProps) => (
  <div className={cx(styles.figure, warn && styles.warn)}>
    <span className="section">{name}</span>
    <span className={cx("num", !still && "live", styles.value)}>{value}</span>
    <p>{about}</p>
  </div>
);

const KINDS: { kind: keyof Damage; name: string; about: string }[] = [
  { kind: "crc", name: "Damaged", about: "Bytes have changed on the way." },
  { kind: "length", name: "Wrong length", about: "Longer than any message can be." },
  { kind: "version", name: "Unknown version", about: "From firmware with another protocol." },
];

/** Messages that could not be read, what that means and what to do about it. */
function DamageReport() {
  const errors = useLink((l): LinkInfo["errors"] => l.errors) ?? NO_DAMAGE;
  const recent = useRecentDamage(errors);
  const connected = useLink((l) => l.source !== null) ?? false;
  const noise = recent.crc + recent.length;
  const calm = !connected ? "They are counted from the moment a board is connected."
    : errors.crc + errors.length === 0 ? "Every message has arrived whole."
    : "None in the last minute. A few do no harm: they are left out, and the next one comes 20 ms later.";
  return (
    <section>
      <h3 className="section">Messages that could not be read</h3>
      <dl className={styles.damage}>
        {KINDS.map(({ kind, name, about }) => (
          <div key={kind} data-some={errors[kind] > 0 || undefined}>
            <dt>
              {name}
              <span>{about}</span>
            </dt>
            <dd className="num">{errors[kind].toLocaleString("en-US")}</dd>
          </div>
        ))}
      </dl>
      {noise > 0 && <Notice tone="warn">{noise} in the last minute. Use another cable or another USB port, without a hub. If the port is not a Teensy, check its baud rate.</Notice>}
      {errors.version > 0 && <Notice tone="warn">The board speaks a version of the protocol that this program does not know. Flash the firmware that belongs to this ground station.</Notice>}
      {noise + errors.version === 0 && <p className={styles.advice}>{calm}</p>}
    </section>
  );
}
