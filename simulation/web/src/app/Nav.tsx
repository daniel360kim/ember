import { Fragment } from "react";
import { PAGES } from "../pages/registry";
import { href, useRoute, type PageId } from "./router";
import styles from "./shell.module.css";

/** Order of the work: shape it, fly it, look at results, take it to hardware. */
const GROUPS: PageId[][] = [["overview"], ["design", "aero"], ["fly", "control", "train"], ["runs"], ["deploy", "calibrate"]];

export function Nav() {
  const { page: current } = useRoute();
  const groups = GROUPS.map((ids) => ids.flatMap((id) => PAGES.filter((page) => page.id === id))).filter((group) => group.length > 0);
  return (
    <nav className={styles.nav} aria-label="Pages">
      {groups.map((group, i) => (
        <Fragment key={group[0]!.id}>
          {i > 0 && <div className={styles.navGap} />}
          {group.map(({ id, label, icon: IconShape }) => (
            <a key={id} href={href(id)} className={styles.navItem} aria-current={id === current ? "page" : undefined}>
              <IconShape size={18} />
              {label}
            </a>
          ))}
        </Fragment>
      ))}
    </nav>
  );
}
