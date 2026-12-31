import { cx } from "@studio/lib/dom";
import { tip } from "@studio/ui";
import studio from "@studio/app/shell.module.css";
import { useAssistantView } from "../live";
import { PAGES } from "../pages/registry";
import { AssistantIcon } from "./AssistantIcon";
import { href, useRoute } from "./router";
import { useSettings } from "./settings";
import styles from "./shell.module.css";

export const ASSISTANT_KEYS = "mod+i";

/** The navigation of Ember Studio. In a narrow window only the icons are left. */
export function Nav() {
  const { page: current } = useRoute();
  const { assistant, set } = useSettings();
  // It waits for an answer that nobody sees while the drawer is closed.
  const asking = useAssistantView((s) => s.question !== null) && !assistant;
  return (
    <nav className={cx(studio.nav, styles.nav)} aria-label="Pages">
      {PAGES.map(({ id, label, icon: IconShape }) => (
        <a key={id} href={href(id)} className={studio.navItem} aria-current={id === current ? "page" : undefined} aria-label={label} {...tip(label, { side: "right" })}>
          <IconShape size={18} />
          <span className={styles.navLabel}>{label}</span>
        </a>
      ))}
      <div className={styles.spacer} />
      <button
        type="button"
        className={cx(studio.navItem, styles.navButton)}
        aria-label={asking ? "Assistant, needs your answer" : "Assistant"}
        aria-expanded={assistant}
        data-asking={asking || undefined}
        onClick={() => set({ assistant: !assistant })}
        {...tip(asking ? "The assistant needs your answer" : assistant ? "Close the assistant" : "Open the assistant", { side: "right", keys: ASSISTANT_KEYS })}
      >
        <AssistantIcon size={18} />
        <span className={styles.navLabel}>Assistant</span>
      </button>
    </nav>
  );
}

