import type { MotorSummary } from "../../../api/types";
import { formatNumber } from "../../../lib/format";
import { thrustToWeight, type Bay, type Rest } from "./choose";
import styles from "./motors.module.css";

/** The numbers a motor is chosen by. */
export function MotorFacts({ motor }: { motor: MotorSummary }) {
  const facts: [string, string][] = [
    ["Impulse", `${formatNumber(motor.impulse, 3)} N s`],
    ["Average thrust", `${formatNumber(motor.average_thrust, 3)} N`],
    ["Burn time", `${formatNumber(motor.burn_time, 3)} s`],
    ["Size", `${formatNumber(motor.diameter * 1000, 3)} × ${formatNumber(motor.length * 1000, 3)} mm`],
    ["Loaded mass", `${formatNumber(motor.total_mass * 1000, 3)} g`],
    ["Propellant", `${formatNumber(motor.propellant_mass * 1000, 3)} g`],
  ];
  return (
    <dl className={styles.facts}>
      {facts.map(([name, value]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd className="num">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Whether a motor lifts the rocket, in words. */
export function Lift({ rest, motor, bay }: { rest: Rest | null; motor: Pick<MotorSummary, "average_thrust" | "total_mass" | "diameter">; bay?: Bay | null }) {
  const ratio = rest && thrustToWeight(rest, motor);
  const tight = bay && motor.diameter > bay.diameter + 0.0005;
  return (
    <p className={styles.lift}>
      {ratio !== null && (
        <>
          <span className="num">{formatNumber(ratio, 3)}</span> times the weight on the pad{ratio < 1.2 && ", too little to leave it safely"}.
        </>
      )}
      {tight && ` It is wider than ${bay.name} inside, ${formatNumber(bay.diameter * 1000, 3)} mm.`}
    </p>
  );
}
