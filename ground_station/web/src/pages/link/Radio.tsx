import { useState } from "react";
import { NumberField, Segmented } from "@studio/ui";
import { CommandButton, useRefusal } from "@/live";
import styles from "./link.module.css";

const RATES = [5, 10, 20, 30, 50].map((value) => ({ value, label: String(value) }));
/** What the firmware begins with. It does not say what is set now. */
const AT_START = 20;

/** How often the board sends over the radio. */
export function Radio() {
  const [hz, setHz] = useState<number | null>(AT_START);
  const refusal = useRefusal("radio_rate");
  return (
    <section>
      <h3 className="section">Radio</h3>
      <p className={styles.advice}>
        How often the board sends over the radio. It starts with {AT_START} a second; USB always gets 50. The receiver on the ground has no firmware yet.
      </p>
      <div className={styles.radio}>
        <Segmented label="Messages per second" size="sm" options={RATES} value={hz ?? 0} onChange={setHz} />
        <span className="dim">or</span>
        <NumberField size="sm" className={styles.exact} value={hz} onChange={setHz} meta={{ unit: "Hz" }} min={1} max={50} integer aria-label="Messages per second, exact" disabled={refusal !== null} />
      </div>
      <CommandButton name="radio_rate" args={{ hz }} explain="beside" unless={hz === null ? "Enter a rate first." : null}>
        {/* Not "Set the rate": what is typed and out of range is not sent. */}
        Set to {hz ?? AT_START} Hz
      </CommandButton>
    </section>
  );
}
