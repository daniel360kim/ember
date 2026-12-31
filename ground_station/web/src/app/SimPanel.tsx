import { useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent } from "react";
import { Button, ChevronDownIcon, CloseIcon, FlameIcon, GripIcon, IconButton, Menu, Segmented, toast, Toggle, type MenuEntry } from "@studio/ui";
import { api, type SimRequest } from "../api/client";
import type { SimInfo } from "../api/types";
import { digits, show } from "../domain/format";
import { Level } from "../domain/Level";
import { inFlight } from "../domain/phases";
import { useBoard, useSim } from "../live";
import { throttled } from "../live/pulse";
import styles from "./band.module.css";

async function act(what: SimRequest, failure: string): Promise<void> {
  try {
    await api.sim(what);
  } catch (error) {
    toast.error(failure, error);
  }
}

const WHOLE: SimRequest = { imu_fault: false, baro_fault: false, frozen: false, gauge_fault: false };
/** What can go wrong with the board, to see what the ground station says about it. */
const faults = (now: SimInfo["fault"]): MenuEntry[] => [
  { label: "Motion sensor does not answer", checked: now === "imu", onSelect: () => void act({ ...WHOLE, imu_fault: true, restart: true }, "The sensor could not be broken") },
  { label: "Barometer does not answer", checked: now === "baro", onSelect: () => void act({ ...WHOLE, baro_fault: true, restart: true }, "The sensor could not be broken") },
  { label: "Both sensors freeze", checked: now === "frozen", onSelect: () => void act({ ...WHOLE, frozen: true }, "The sensors could not be frozen") },
  { label: "Battery voltage is not measured", checked: now === "gauge", onSelect: () => void act({ ...WHOLE, gauge_fault: true }, "The measurement could not be broken") },
  "separator",
  { label: "Repair everything and restart", disabled: now === null, onSelect: () => void act({ ...WHOLE, restart: true }, "The board could not be repaired") },
];

/** Leans per second that are sent while the pad is dragged. */
const LEANS = 15;

/**
 * What one can do to the simulated rocket, and what somebody next to it would see. It stays open while other things are
 * pressed, and can be moved out of the way.
 */
export function SimPanel({ onClose }: { onClose: () => void }) {
  const sim = useSim();
  const phase = useBoard((b) => b.phase);
  const panel = useRef<HTMLElement>(null);
  const grip = useRef<{ x: number; y: number } | null>(null);
  const [moved, setMoved] = useState({ x: 0, y: 0 });
  const lean = useMemo(() => throttled((x: number, y: number) => void act({ lean: [x, y] }, "The board could not be leaned"), 1000 / LEANS), []);
  /** Where it is held while it is dragged; the station answers a moment later. */
  const [held, setHeld] = useState<[number, number] | null>(null);
  useEffect(() => {
    if (!held) return;
    const timer = setTimeout(() => setHeld(null), 600);
    return () => clearTimeout(timer);
  }, [held]);
  if (!sim) return null;

  const drag = (event: PointerEvent) => {
    const from = grip.current;
    const box = panel.current?.getBoundingClientRect();
    if (!from || !box) return;
    // It stays inside the window.
    const [dx, dy] = [event.clientX - from.x, event.clientY - from.y];
    const x = Math.min(Math.max(dx, 8 - box.left), innerWidth - 8 - box.right);
    const y = Math.min(Math.max(dy, 8 - box.top), innerHeight - 8 - box.bottom);
    grip.current = { x: from.x + x, y: from.y + y };
    setMoved((m) => ({ x: m.x + x, y: m.y + y }));
  };
  const [leanX, leanY] = held ?? sim.lean;
  return (
    <section ref={panel} className={styles.panel} aria-label="Simulated board" style={{ transform: `translate(${moved.x}px, ${moved.y}px)` } as CSSProperties}>
      <header
        className={styles.panelHeader}
        onPointerDown={(event) => {
          if ((event.target as Element).closest("button")) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          grip.current = { x: event.clientX, y: event.clientY };
        }}
        onPointerMove={drag}
        onPointerUp={() => (grip.current = null)}
        onPointerCancel={() => (grip.current = null)}
      >
        <GripIcon size={14} />
        <h2>Simulated board</h2>
        <IconButton icon={CloseIcon} label="Close" size="sm" onClick={onClose} />
      </header>

      <div className={styles.lean}>
        <Level
          lean={[leanX, leanY]} size={128} label="Lean the simulated rocket by hand"
          onLean={(next) => {
            setHeld(next);
            lean(...next);
          }}
        />
        <div className={styles.leanText}>
          <h3 className="section">Lean by hand</h3>
          <p>Drag the dot. Double click stands it up again.</p>
          <dl>
            <dt>x</dt>
            <dd className="num">{show(leanX, "angle")}</dd>
            <dt>y</dt>
            <dd className="num">{show(leanY, "angle")}</dd>
          </dl>
        </div>
      </div>

      <div className={styles.switches}>
        <Toggle checked={sim.battery} label="Battery" onChange={(battery) => void act({ battery }, "The battery could not be changed")} />
        <Toggle checked={sim.card} label="SD card" onChange={(card) => void act({ card }, "The card could not be changed")} />
        <Menu align="end" items={faults(sim.fault)} trigger={<Button size="sm" className={styles.faults}>{sim.fault ? "1 fault" : "Faults"} <ChevronDownIcon size={13} /></Button>} />
      </div>
      <div className={styles.mount}>
        <span>Real nozzle mount</span>
        <Segmented
          label="Real nozzle mount" size="sm" value={sim.mount} options={[{ value: "xy", label: "X/Y" }, { value: "polar", label: "Polar" }]}
          onChange={(mount) => void act({ mount }, "The mount could not be changed")}
        />
      </div>
      <div className={styles.buttons}>
        <Button icon={FlameIcon} disabled={inFlight(phase)} onClick={() => void act({ launch: true }, "It did not launch")}>
          Light the motor
        </Button>
        <Button onClick={() => void act({ restart: true }, "The board could not be restarted")}>Restart</Button>
        <Button onClick={() => void act({ unplug: true }, "The cable could not be pulled")}>Unplug</Button>
      </div>

      <dl className={styles.truth}>
        <div>
          <dt>Nozzle really at</dt>
          <dd className="num">
            x {digits(sim.nozzle[0], "nozzle").padStart(5)}° y {digits(sim.nozzle[1], "nozzle").padStart(5)}°
          </dd>
        </div>
        <div>
          <dt>Parachute servo really at</dt>
          <dd className="num">
            {show(sim.chute.angle, "servo")}, <span data-released={sim.chute.released || undefined}>{sim.chute.released ? "released" : "holding"}</span>
          </dd>
        </div>
      </dl>
    </section>
  );
}
