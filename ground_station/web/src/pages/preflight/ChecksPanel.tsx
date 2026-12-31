import { useEffect, useState } from "react";
import { cx } from "@studio/lib/dom";
import { ArrowRightIcon, Button, CheckIcon, ClockIcon, ErrorIcon, InfoIcon, Panel, SuccessIcon, WarningIcon, type Icon } from "@studio/ui";
import type { Check, CheckStatus } from "@/api/types";
import { navigate, type PageId } from "@/app/router";
import { OverrideButton } from "@/domain/overrides";
import { CommandButton, useBoard, useLive } from "@/live";
import styles from "./preflight.module.css";
import { needsAttention, sorted } from "./readiness";

const NONE: Check[] = [];
const ICONS: Record<CheckStatus, Icon> = { ok: SuccessIcon, warn: WarningIcon, fail: ErrorIcon, busy: ClockIcon, unknown: InfoIcon };
const TONES = { ok: "ok", warn: "warn", fail: "danger", busy: "accent", unknown: "neutral" } as const;
const WORDS = { ok: "In order", warn: "Look", fail: "Failed", busy: "Checking", unknown: "Not known" } as const;

/** How long a check that is in order again stays among those that were not, ms. */
const LINGER = 5000;

/**
 * What was wrong a moment ago stays in its place, now in green. So one sees that something has helped, and a value at the edge
 * of its limit does not make the list jump.
 */
function useKept(auto: readonly Check[]): Record<string, CheckStatus> {
  const [kept, setKept] = useState<Record<string, CheckStatus>>({});
  const wrong = JSON.stringify(Object.fromEntries(auto.filter(needsAttention).map((c) => [c.id, c.status])));
  useEffect(() => {
    const now = JSON.parse(wrong) as Record<string, CheckStatus>;
    setKept((before) => ({ ...before, ...now }));
    const timer = setTimeout(() => setKept(now), LINGER);
    return () => clearTimeout(timer);
  }, [wrong]);
  return kept;
}

/** What the station can tell from what the board sends. First what is not in order, in full; the rest is quiet. */
export function ChecksPanel({ onShowTests }: { onShowTests: () => void }) {
  const all = useLive((s) => s.checks.auto) ?? NONE;
  const problem = useBoard((b) => b.problem !== null) ?? false;
  // The fault of a sensor is at the top of the page already, in the same words.
  const auto = problem ? all.filter((c) => c.id !== "sensors") : all;
  const { attention, overridden, groups } = sorted(auto, useKept(auto));
  const fine = auto.filter((c) => c.status === "ok").length;
  return (
    <Panel title="Checks" meta={`${fine} of ${auto.length} in order${overridden.length > 0 ? `, ${overridden.length} overridden` : ""}`} className={styles.checks} flush>
      {attention.length > 0 && (
        <ul className={styles.attention}>
          {attention.map((check) => (
            <Attention key={check.id} check={check} onShowTests={onShowTests} />
          ))}
        </ul>
      )}
      {overridden.length > 0 && (
        <section className={styles.overridden} aria-label="Overridden">
          <h3 className="section">Overridden by you</h3>
          <ul>
            {overridden.map((check) => (
              <Overridden key={check.id} check={check} />
            ))}
          </ul>
          <p>An override covers only this problem. It ends when you connect again.</p>
        </section>
      )}
      <div className={styles.groups}>
        {groups.map(({ name, checks }) => (
          <section key={name}>
            <h3 className="section">{name}</h3>
            {checks.map((check) => (
              <Fine key={check.id} check={check} onShowTests={onShowTests} />
            ))}
          </section>
        ))}
      </div>
    </Panel>
  );
}

interface RowProps {
  check: Check;
  onShowTests: () => void;
}

function Attention({ check, onShowTests }: RowProps) {
  const Shape = ICONS[check.status];
  return (
    <li data-tone={TONES[check.status]}>
      <Shape size={18} />
      <div className={styles.checkHead}>
        <strong>{check.title}</strong>
        <span className={cx("live", styles.checkValue)}>{check.value ?? WORDS[check.status]}</span>
      </div>
      <p>
        {check.detail}
        {check.override?.refused && <span className="dim"> {check.override.refused}</span>}
      </p>
      <div className={styles.actions}>
        <Help check={check} onShowTests={onShowTests} />
        {check.override && check.override.refused === null && <OverrideButton id={check.id} title={check.title} on={false} />}
      </div>
    </li>
  );
}

/** What is wrong stays readable, and one press makes it count again. */
function Overridden({ check: { id, title, status, value, detail } }: { check: Check }) {
  const Shape = ICONS[status];
  return (
    <li data-tone={TONES[status]}>
      <Shape size={14} />
      <div className={styles.checkHead}>
        <strong>{title}</strong>
        <span className={cx("live", styles.checkValue)}>{value ?? WORDS[status]}</span>
      </div>
      <p>{status === "ok" ? "In order again. The override is no longer needed." : detail}</p>
      <OverrideButton id={id} title={title} on />
    </li>
  );
}

function Fine({ check, onShowTests }: RowProps) {
  const busy = check.status === "busy";
  const Shape = busy ? ClockIcon : CheckIcon;
  return (
    <div className={styles.fine} data-tone={TONES[check.status]}>
      <Shape size={14} />
      <div className={styles.checkHead}>
        <span>{check.title}</span>
        <span className={cx("live", styles.checkValue)}>{check.value ?? WORDS[check.status]}</span>
      </div>
      {check.detail && <p>{check.detail}</p>}
      {(check.action || check.override) && (
        <div className={styles.actions}>
          <Help check={check} onShowTests={onShowTests} quiet />
          {check.override && <OverrideButton id={check.id} title={check.title} on={false} className={styles.help} />}
        </div>
      )}
    </div>
  );
}

/** The one press that helps, if there is one. */
function Help({ check: { action }, onShowTests, quiet = false }: RowProps & { quiet?: boolean }) {
  if (!action) return null;
  const look = { size: "sm", variant: quiet ? "quiet" : "default", className: styles.help } as const;
  if (action.command) {
    return (
      <CommandButton name={action.command} args={action.args} {...look}>
        {action.label}
      </CommandButton>
    );
  }
  // The self tests are on this page.
  const here = action.page === "preflight";
  return (
    <Button {...look} onClick={() => (here ? onShowTests() : navigate(action.page as PageId))}>
      {here ? "Show them" : action.label}
      {!here && <ArrowRightIcon size={13} />}
    </Button>
  );
}
