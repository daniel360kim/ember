import styles from "./keyhint.module.css";
import { keyLabels } from "./keys";

/** Shows a shortcut such as "mod+k" with the names of this platform's keys. */
export function KeyHint({ keys }: { keys: string }) {
  return (
    <span className={styles.keys}>
      {keyLabels(keys).map((label) => (
        <kbd key={label}>{label}</kbd>
      ))}
    </span>
  );
}
