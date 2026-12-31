import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { cx } from "@studio/lib/dom";
import { KeyHint, LockIcon, tip, toast } from "@studio/ui";
import { matchesKeys } from "@studio/ui/keys";
import { useModals } from "@studio/ui/modals";
import { isHot } from "../domain/phases";
import { run, useBoard, useLink, useLive, useRefusal, useStaleness } from "../live";
import { useLiveStore } from "../live/store";
import { href } from "./router";
import styles from "./shell.module.css";

export const DISARM_KEYS = "mod+.";

/** Disarms, and says so when it did not work. Whether it did is shown by the telemetry, not by the answer. */
export async function disarm(): Promise<void> {
  const { ok, message } = await run("disarm");
  if (!ok) return toast.error(`Not disarmed. ${message}`);
  // After a landing the board says yes and changes nothing. The button stays, so the reason has to be said.
  if (useLiveStore.getState().state?.board.armed) toast.info(message);
}

/** From arming on, or while the board says so itself. A link that is silent does not make it safe. */
export const useHot = (): boolean => useBoard((b) => b.armed || isHot(b.phase)) ?? false;

/**
 * The same, and while nothing is heard what was so last. A cable that came loose does not disarm the rocket, and the
 * button does not vanish from under the finger. In a replay there is nothing to disarm.
 */
function useProbablyHot(): boolean {
  const hot = useHot();
  const { state, gone } = useStaleness();
  const [last, setLast] = useState(hot);
  const replay = useLink((l) => l.source === "replay");
  const now = state === "closed" || replay ? false : gone ? last : hot;
  if (now !== last) setLast(now);
  return now;
}

/** The shortcut works everywhere, also in a dialog or a text field, and whether or not the board seems to be armed. */
function useDisarmKey(): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.repeat || !matchesKeys(event, DISARM_KEYS)) return;
      event.preventDefault();
      event.stopPropagation();
      const link = useLiveStore.getState().state?.link;
      if (link?.status !== "closed" && link?.source !== "replay") void disarm();
    };
    addEventListener("keydown", onKeyDown, true);
    return () => removeEventListener("keydown", onKeyDown, true);
  }, []);
}

/**
 * The button at the right end of the top bar. Its place is always kept free, and it is laid over the page, or over the
 * dialog that covers the page, so that it can be pressed at any time.
 */
export function Disarm() {
  useDisarmKey();
  const hot = useProbablyHot();
  const { gone } = useStaleness();
  const refusal = useRefusal("disarm");
  const replay = useLink((l) => l.source === "replay");
  const layer = useModals((s) => s.open.at(-1));
  const overridden = useLive((s) => s.checks.overridden) ?? 0;
  const [pressed, setPressed] = useState(0);
  if (!hot) {
    return (
      <div className={styles.disarmSlot}>
        {!gone && !replay && (
          <>
            <span className={cx("live", styles.safe)}><LockIcon size={14} />Not armed</span>
            {overridden > 0 && <a className={styles.overridden} href={href("preflight")}>{overridden === 1 ? "1 check" : `${overridden} checks`} overridden</a>}
          </>
        )}
      </div>
    );
  }
  const press = () => {
    setPressed((n) => n + 1);
    void disarm().finally(() => setPressed((n) => n - 1));
  };
  return (
    <div className={styles.disarmSlot}>
      {createPortal(
        <span className={styles.disarmPlace} {...tip(refusal ?? undefined)}>
          <button type="button" className={styles.disarm} disabled={refusal !== null} aria-busy={pressed > 0 || undefined} aria-keyshortcuts="Control+." onClick={press}>
            <span>{pressed > 0 ? "Disarming" : "DISARM"}</span>
            <KeyHint keys={DISARM_KEYS} />
          </button>
        </span>,
        layer ?? document.body,
      )}
    </div>
  );
}
