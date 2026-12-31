import { useEffect, useMemo, useRef, useState } from "react";
import { cx } from "@studio/lib/dom";
import { ErrorIcon, Popover, WarningIcon } from "@studio/ui";
import type { Alert } from "../api/types";
import { CommandButton, useLink, useLive, useStaleness } from "../live";
import styles from "./band.module.css";
import { linkAlert } from "./link";
import { useConnected, usePageExplains } from "./NothingConnected";
import { href, useRoute, type PageId } from "./router";

/** An alert that comes and goes does not open and close the strip each time, ms. */
const LINGER = 5000;

const NONE: Alert[] = [];

/** Danger first, otherwise in the order of the server. */
export const byUrgency = (alerts: readonly Alert[]): Alert[] => [...alerts.filter((a) => a.tone === "danger"), ...alerts.filter((a) => a.tone !== "danger")];

/** What the station says about the board, and what is wrong with the connection itself. */
function useAlerts(): Alert[] {
  const alerts = useLive((s) => s.alerts) ?? NONE;
  const { state, age } = useStaleness();
  const error = useLink((l) => l.error);
  const explained = usePageExplains((s) => s.pages > 0);
  const link = JSON.stringify(explained ? null : linkAlert(state, age, error)); // the same text, the same alert
  return useMemo(() => {
    const own = JSON.parse(link) as Alert | null;
    // What the station said last counts no longer once it is gone.
    const heard = state === "off" ? NONE : alerts;
    // It says itself, and better, when an armed board is silent. Only the reason of a lost port is news then.
    return own && !(state === "stale" && heard.some((a) => a.id === "lost")) ? [...heard, own] : heard;
  }, [alerts, link, state]);
}

/**
 * What needs attention, on every page: the most urgent in full, with what can be done about it, and the names of the others.
 * The strip has the same height for one alert as for many, and it stays for a moment after the last one, so that the page
 * below moves once and not with every change.
 */
export function Alerts() {
  const alerts = useAlerts();
  const connected = useConnected();
  const [kept, setKept] = useState(NONE);
  const more = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (alerts.length > 0) return setKept(alerts);
    const timer = setTimeout(() => setKept(NONE), LINGER);
    return () => clearTimeout(timer);
  }, [alerts]);

  const over = alerts.length === 0;
  const [first, second, ...others] = byUrgency(over ? kept : alerts);
  // Without a board there is nobody to say that something is over.
  if (!first || (over && !connected)) return null;
  return (
    <div className={styles.alerts} data-tone={over ? "over" : first.tone}>
      <div className={styles.first} role="alert">
        <Line alert={first} over={over} />
      </div>
      {!over && <Action alert={first} />}
      {second && !over && (
        <button ref={more} type="button" className={styles.more} data-tone={second.tone} aria-expanded={open} onClick={() => setOpen(!open)}>
          <strong className="truncate">{second.title}</strong>
          <span>{others.length > 0 ? `and ${others.length} more` : "Show"}</span>
        </button>
      )}
      {open && second && !over && (
        <Popover anchor={more.current} align="end" onClose={() => setOpen(false)} className={styles.all}>
          {[first, second, ...others].map((alert) => (
            <div key={`${alert.id} ${alert.title}`}>
              <Line alert={alert} over={false} />
              <Action alert={alert} />
            </div>
          ))}
        </Popover>
      )}
    </div>
  );
}

function Line({ alert: { tone, title, detail }, over }: { alert: Alert; over: boolean }) {
  const Shape = tone === "danger" ? ErrorIcon : WarningIcon;
  return (
    <div className={cx(styles.line, over && styles.over)} data-tone={tone}>
      <Shape size={16} />
      <p>
        <strong>{title}</strong>
        {over ? "No longer so" : detail}
      </p>
    </div>
  );
}

/** The check of the station that is about the same thing. It knows what helps, by one press. */
const CHECKS: Record<string, string> = { error: "sensors", chute: "chute" };
/** Pages where something can be done about the others. */
const PLACES: Record<string, { label: string; page: PageId }> = {
  restart: { label: "Open Gains", page: "gains" },
  battery: { label: "Open Preflight", page: "preflight" },
  log: { label: "Open Preflight", page: "preflight" },
  frozen_imu: { label: "Open Preflight", page: "preflight" },
  frozen_baro: { label: "Open Preflight", page: "preflight" },
  error: { label: "Open Preflight", page: "preflight" },
  link: { label: "Open Flight", page: "flight" },
};

function Action({ alert: { id } }: { alert: Alert }) {
  const action = useLive((s) => s.checks.auto.find((c) => c.id === CHECKS[id])?.action ?? null);
  const { state } = useStaleness();
  const { page } = useRoute();
  // The start page has the list of ports when nothing is connected.
  const nothingThere = useLive((s) => id === "restart" && !s.gains.forgotten);
  const place = nothingThere || (id === "link" && state !== "closed") ? undefined : PLACES[id];
  return (
    <span className={styles.actions}>
      {action?.command && (
        <CommandButton name={action.command} args={action.args} size="sm" className={styles.press}>
          {action.label}
        </CommandButton>
      )}
      {place && place.page !== page && <a href={href(place.page)}>{place.label}</a>}
    </span>
  );
}
