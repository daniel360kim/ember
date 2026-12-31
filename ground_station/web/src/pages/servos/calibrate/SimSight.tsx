import type { ReactNode } from "react";
import { Button, toast } from "@studio/ui";
import { api } from "@/api/client";
import { digits, show } from "@/domain/format";
import { NozzlePad } from "@/domain/NozzlePad";
import { useBoard, useSim } from "@/live";
import { endOf, planeOf, tiltOf, type Axis } from "./arithmetic";
import { SideView } from "./drawings/SideView";
import { TopView } from "./drawings/TopView";
import styles from "./calibrate.module.css";

/** With the simulated board: what somebody next to a real rocket would see now. */
function Sight({ picture, children }: { picture?: ReactNode; children: ReactNode }) {
  return (
    <section className={styles.sight} aria-label="Simulated: what you would see">
      <h3 className="section">Simulated: what you would see</h3>
      {picture && <div className={styles.sightPicture}>{picture}</div>}
      <div className={styles.sightWords}>{children}</div>
    </section>
  );
}

/** The nozzle from the side: along an axis, or across the plane of its tilt. With `ruler` also how far a point at that length has moved. */
export function SimSide({ along, ruler }: { along: Axis | "tilt"; ruler?: number | null }) {
  const sim = useSim();
  if (!sim) return null;
  const angle = along === "tilt" ? tiltOf(sim.nozzle) : endOf(sim.nozzle)[along === "x" ? 0 : 1];
  return (
    <Sight picture={<SideView label="The simulated nozzle" nozzles={[{ angle, as: "real" }]} right={along === "tilt" ? undefined : `+${along.toUpperCase()}`} />}>
      <p>
        An angle gauge shows <strong className="num" data-testid="gauge">{digits(angle, "angle")}°</strong>
      </p>
      {ruler && (
        <p>
          The point is <strong className="num">{(1000 * ruler * Math.sin((angle * Math.PI) / 180)).toFixed(1)} mm</strong> from the center line
        </p>
      )}
    </Sight>
  );
}

/** The plane in which the nozzle tilts, from the nose. */
export function SimPlane() {
  const sim = useSim();
  if (!sim) return null;
  const plane = planeOf(sim.nozzle);
  return (
    <Sight picture={<TopView label="The simulated nozzle" planes={plane === null ? [] : [{ angle: plane, as: "real" }]} />}>
      {plane === null ? (
        <p>The nozzle is straight, so there is no direction to see.</p>
      ) : (
        <p>
          It tilts <strong className="num" data-testid="plane">{digits(plane, "angle")}°</strong> from the line of the X marks
        </p>
      )}
    </Sight>
  );
}

const LEANS: { label: string; lean: [number, number] }[] = [
  { label: "+X", lean: [10, 0] },
  { label: "−X", lean: [-10, 0] },
  { label: "+Y", lean: [0, 10] },
  { label: "−Y", lean: [0, -10] },
  { label: "Upright", lean: [0, 0] },
];

/** Leans the simulated rocket, as somebody would do by hand. */
export function SimHand() {
  const sim = useSim();
  if (!sim) return null;
  const lean = (to: [number, number]) => void api.sim({ lean: to }).catch((error: unknown) => toast.error("The simulated rocket could not be leaned", error));
  return (
    <div className={styles.hand}>
      {LEANS.map(({ label, lean: to }) => (
        <Button key={label} size="sm" aria-pressed={sim.lean[0] === to[0] && sim.lean[1] === to[1]} onClick={() => lean(to)}>
          {label}
        </Button>
      ))}
    </div>
  );
}

/** Where the end of the nozzle really goes while the rocket is leaned. */
export function SimSteering({ limit, round }: { limit: number; round: boolean }) {
  const sim = useSim();
  const lean = useBoard((b) => b.lean);
  if (!sim) return null;
  const [x, y] = endOf(sim.nozzle);
  return (
    <Sight picture={<NozzlePad command={null} lean={lean} real={sim.nozzle} limit={limit} round={round} />}>
      <p>
        The end of the nozzle is at <strong className="num">x {digits(x, "angle")}° y {digits(y, "angle")}°</strong>, and the nose leans to the circle.
      </p>
      <p>Lean it towards</p>
      <SimHand />
    </Sight>
  );
}

export function SimLeaning() {
  const sim = useSim();
  if (!sim) return null;
  return (
    <Sight>
      <p>Lean the simulated rocket towards</p>
      <SimHand />
    </Sight>
  );
}

export function SimChute() {
  const sim = useSim();
  if (!sim) return null;
  const { angle, released } = sim.chute;
  return (
    <Sight>
      <p data-testid="chute" data-released={released}>
        The servo stands at <span className="num">{show(angle, "servo")}</span> and {released ? <strong>the parachute has let go</strong> : <strong>the parachute is held</strong>}.
      </p>
    </Sight>
  );
}
