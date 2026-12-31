import { ArrowUpIcon, Button, PauseIcon } from "@studio/ui";
import type { Following } from "./follow";
import styles from "./link.module.css";

/** Holds a list still, or lets it go on. Says how much has come in the meantime. */
export function FollowButton({ following: { held, waiting, hold, follow } }: { following: Following<unknown> }) {
  if (held === null) {
    return (
      <Button size="sm" variant="quiet" icon={PauseIcon} onClick={() => hold("hand")}>
        Hold
      </Button>
    );
  }
  return (
    <Button size="sm" icon={ArrowUpIcon} className={styles.held} onClick={follow}>
      Show the newest{waiting > 0 && <span className="num">{waiting > 999 ? "999+" : waiting}</span>}
    </Button>
  );
}
