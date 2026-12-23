import { useRef, useState } from "react";
import { createVehicle, saveVehicle, STARTER_VEHICLE, switchVehicle } from "../domain/vehicle";
import { cx } from "../lib/dom";
import { formatNumber } from "../lib/format";
import { useVehicles } from "../state/catalog";
import { useVehicle } from "../state/vehicle";
import { Button, CheckIcon, ChevronDownIcon, DesignIcon, PlusIcon, Popover, SaveIcon, tip } from "../ui";
import styles from "./shell.module.css";

/** The current vehicle, shared by every page. */
export function VehiclePicker() {
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const name = useVehicle((s) => s.draft?.name);
  const dirty = useVehicle((s) => s.dirty);
  const loading = useVehicle((s) => s.loading);
  return (
    <>
      <button
        ref={button}
        type="button"
        className={cx(styles.barButton, styles.vehicle)}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`Vehicle: ${name ?? "none"}${dirty ? ", unsaved changes" : ""}`}
        onClick={() => setOpen(!open)}
      >
        <DesignIcon size={14} />
        <span className={cx("truncate", styles.vehicleName)}>{name ?? (loading ? "Opening" : "No vehicle")}</span>
        {dirty && <span className={styles.unsaved} {...tip("Unsaved changes")} />}
        <ChevronDownIcon size={14} />
      </button>
      {dirty && (
        <Button size="sm" icon={SaveIcon} onClick={() => void saveVehicle()} {...tip("Save the vehicle", { keys: "mod+s" })}>
          Save
        </Button>
      )}
      {open && (
        <Popover anchor={button.current} onClose={() => setOpen(false)} className={styles.pickerPanel}>
          <VehicleList onDone={() => setOpen(false)} />
        </Popover>
      )}
    </>
  );
}

function VehicleList({ onDone }: { onDone: () => void }) {
  const { data: vehicles, error } = useVehicles();
  const current = useVehicle((s) => s.id);
  return (
    <>
      <div className={styles.pickerList}>
        {vehicles?.map((v) => (
          <button
            key={v.id}
            type="button"
            className={styles.pickerItem}
            aria-current={v.id === current || undefined}
            onClick={() => {
              onDone();
              void switchVehicle(v.id);
            }}
          >
            {v.id === current ? <CheckIcon size={14} /> : <span />}
            <span className="truncate">{v.name}</span>
            <span className={cx("num", styles.pickerFigures)}>
              {v.length !== null && `${formatNumber(v.length, 3)} m`}
              {v.mass !== null && `  ${formatNumber(v.mass, 3)} kg`}
            </span>
          </button>
        ))}
        {vehicles?.length === 0 && <p className={styles.panelMessage}>The workspace has no vehicles yet.</p>}
        {error && <p className={styles.panelMessage}>{error.message}</p>}
      </div>
      <div className={styles.panelFooter}>
        <Button
          size="sm"
          icon={PlusIcon}
          onClick={() => {
            onDone();
            void createVehicle(STARTER_VEHICLE);
          }}
        >
          New vehicle
        </Button>
      </div>
    </>
  );
}
