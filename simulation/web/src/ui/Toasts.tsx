import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { create } from "zustand";
import { ApiError, errorMessage } from "../api/client";
import { cx } from "../lib/dom";
import { sentence } from "../lib/format";
import { placeName } from "../lib/path";
import { Button, IconButton } from "./Button";
import { CloseIcon, ErrorIcon, InfoIcon, SuccessIcon, WarningIcon } from "./icons";
import { useModals } from "./modals";
import styles from "./toasts.module.css";

type Tone = "success" | "info" | "warning" | "error";

interface Toast {
  id: number;
  tone: Tone;
  text: string;
  detail?: string;
  action?: { label: string; run: () => void };
}

type Extra = Pick<Toast, "detail" | "action">;

const useToasts = create<{ toasts: Toast[] }>(() => ({ toasts: [] }));
let count = 0;

function show(tone: Tone, text: string, extra: Extra = {}): void {
  const toast = { id: ++count, tone, text, ...extra };
  // Repeating a message replaces it instead of piling up.
  useToasts.setState((s) => ({ toasts: [...s.toasts.filter((t) => t.text !== text || t.detail !== extra.detail), toast].slice(-4) }));
}

const dismiss = (id: number) => useToasts.setState((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));

/** Short notices in the corner, for results that are not visible where the action was. */
export const toast = {
  success: (text: string, extra?: Extra) => show("success", text, extra),
  info: (text: string, extra?: Extra) => show("info", text, extra),
  warning: (text: string, extra?: Extra) => show("warning", text, extra),
  /** `toast.error("Could not save", error)`. `document`: what was sent, to name the places of its mistakes. */
  error(text: string, error?: unknown, document?: unknown): void {
    const fields = error instanceof ApiError ? error.errors : [];
    const places = fields.slice(0, 3).map((e) => [placeName(document, e.path), e.path ? e.message : sentence(e.message)].filter(Boolean).join(": "));
    const detail = places.length ? places.join("\n") : error === undefined ? undefined : sentence(errorMessage(error));
    show("error", text, { detail });
  },
};

const ICONS = { success: SuccessIcon, info: InfoIcon, warning: WarningIcon, error: ErrorIcon };

/** Mounted once by the shell. */
export function Toasts() {
  const toasts = useToasts((s) => s.toasts);
  const layer = useModals((s) => s.open.at(-1));
  return createPortal(
    <div className={styles.toasts} data-modal={layer !== undefined || undefined} role="region" aria-label="Notices" aria-live="polite">
      {toasts.map((t) => (
        <ToastCard key={t.id} toast={t} />
      ))}
    </div>,
    layer ?? document.body,
  );
}

function ToastCard({ toast: { id, tone, text, detail, action } }: { toast: Toast }) {
  const [held, setHeld] = useState(false);
  useEffect(() => {
    if (held) return;
    const timer = setTimeout(() => dismiss(id), tone === "error" ? 12_000 : 5_000);
    return () => clearTimeout(timer);
  }, [held, id, tone]);
  const IconShape = ICONS[tone];
  return (
    <div
      className={cx(styles.toast, styles[tone])}
      role={tone === "error" ? "alert" : undefined}
      onPointerEnter={() => setHeld(true)}
      onPointerLeave={() => setHeld(false)}
    >
      <IconShape className={styles.icon} />
      <div className={styles.text}>
        <p>{text}</p>
        {detail && <p className={styles.detail}>{detail}</p>}
        {action && (
          <Button
            size="sm"
            variant="quiet"
            className={styles.action}
            onClick={() => {
              dismiss(id);
              action.run();
            }}
          >
            {action.label}
          </Button>
        )}
      </div>
      <IconButton icon={CloseIcon} label="Dismiss" size="sm" onClick={() => dismiss(id)} />
    </div>
  );
}
