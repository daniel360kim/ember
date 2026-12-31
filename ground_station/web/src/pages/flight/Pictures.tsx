import { useRef } from "react";
import { cx, useSize } from "@studio/lib/dom";
import { tip } from "@studio/ui";
import { digits, type QuantityName } from "@/domain/format";
import { Level } from "@/domain/Level";
import { NozzlePad } from "@/domain/NozzlePad";
import { RocketView } from "@/domain/RocketView";
import { useBoard, useLive, useSim } from "@/live";
import styles from "./flight.module.css";

/** Room between the two dials and around them, px. */
const AIR = 32;

/** How the rocket stands: in 3D, on the level, and what the nozzle does about it. */
export function Pictures() {
  const box = useRef<HTMLDivElement>(null);
  const size = useSize(box);
  const dial = Math.min(200, Math.floor(((size?.width ?? 290) - AIR) / 2));
  const lean = useBoard((b) => b.lean);
  const gimbal = useBoard((b) => b.gimbal);
  const mount = useLive((s) => s.servos.mount);
  const sim = useSim();
  return (
    <div className={styles.pictures}>
      <RocketView source="live" />
      <div ref={box} className={styles.dials}>
        <section>
          <h2 className="section">Lean</h2>
          <Level lean={lean} size={dial} />
          <Pair values={lean} of="angle" />
        </section>
        <section>
          <h2 className="section">Nozzle</h2>
          <NozzlePad
            command={gimbal} lean={lean} real={sim?.nozzle} limit={mount?.limit} round={mount?.kind === "polar"} range={mount?.range} size={dial}
          />
          <Pair values={gimbal} of="nozzle" />
        </section>
        <p className={styles.legend} {...tip("Both pictures look down from above the nose, on one scale each. A nozzle that steers right stands on the other side of the middle than the nose.")}>
          <span data-mark="nozzle">Nozzle</span>
          <span data-mark="lean">Nose</span>
          {sim && <span data-mark="real">Real nozzle</span>}
        </p>
      </div>
    </div>
  );
}

function Pair({ values, of }: { values: [number, number] | null; of: QuantityName }) {
  return (
    <p className={cx("num live", styles.pair)}>
      {(["x", "y"] as const).map((axis, i) => (
        <span key={axis}>
          <i>{axis}</i>
          {digits(values?.[i], of)}°
        </span>
      ))}
    </p>
  );
}
