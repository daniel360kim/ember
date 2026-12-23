import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode, type RefObject } from "react";
import { cx } from "../lib/dom";
import { IconButton } from "./Button";
import styles from "./dialog.module.css";
import { CloseIcon } from "./icons";
import { useModals } from "./modals";
import { LayerContext } from "./Popover";

interface DialogProps {
  title: ReactNode;
  onClose: () => void;
  /** Buttons, the default action last. */
  footer?: ReactNode;
  /** Width in px. */
  width?: number;
  /** Body without padding, for content that brings its own. */
  flush?: boolean;
  children: ReactNode;
}

/** Keeps a dialog element open as a modal while the component is mounted. The element marked `data-autofocus` receives the focus. */
export function useModal(ref: RefObject<HTMLDialogElement | null>): void {
  // A layout effect, because closing has to come before React removes the element for the
  // focus to return to where it was.
  useLayoutEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    useModals.setState((s) => ({ open: [...s.open, dialog] }));
    // Not autoFocus, which acts before the dialog is open.
    dialog.querySelector<HTMLElement>("[data-autofocus]")?.focus();
    return () => {
      dialog.close();
      useModals.setState((s) => ({ open: s.open.filter((d) => d !== dialog) }));
    };
  }, [ref]);
}

/** A modal dialog. Render it only while it is open. */
export function Dialog({ title, onClose, footer, width = 520, flush, children }: DialogProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const [layer, setLayer] = useState<HTMLDialogElement | null>(null);
  useModal(ref);
  useLayoutEffect(() => setLayer(ref.current), []);

  return (
    <dialog
      ref={ref}
      className={styles.dialog}
      style={{ "--width": `${width}px` } as CSSProperties}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onPointerDown={(event) => event.target === ref.current && onClose()}
    >
      <LayerContext value={layer}>
        <header className={styles.header}>
          <h2 className={styles.title}>{title}</h2>
          <IconButton icon={CloseIcon} label="Close" size="sm" onClick={onClose} />
        </header>
        <div className={cx(styles.body, flush && styles.flush)}>{children}</div>
        {footer && <footer className={styles.footer}>{footer}</footer>}
      </LayerContext>
    </dialog>
  );
}
