import { Reading } from "@/domain/Value";
import { useBoard } from "@/live";
import styles from "./flight.module.css";

/** What is read from two metres away. The same four at any time, so that nobody has to look for them. */
export function Numbers() {
  const altitude = useBoard((b) => b.altitude);
  const climb = useBoard((b) => b.climb);
  const highest = useBoard((b) => b.highest);
  const tilt = useBoard((b) => b.tilt);
  return (
    <div className={styles.numbers}>
      <Reading label="Altitude" value={altitude} of="altitude" size="xl" className={styles.main} hint="Above the place where zero was set" />
      <Reading label="Climb rate" value={climb} of="climb" size="xl" className={styles.other} hint="From the altitudes of the last half second" />
      <Reading label="Highest point" value={highest} of="altitude" size="xl" className={styles.other} hint="Since arming, or since zero was set" />
      <Reading label="Tilt" value={tilt} of="angle" size="xl" className={styles.other} hint="How far the rocket leans from the vertical" />
    </div>
  );
}
