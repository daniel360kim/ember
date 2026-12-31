import { Page, Tabs } from "@studio/ui";
import { useQueryParam } from "@/app/router";
import { Connection } from "./Connection";
import { Events } from "./Events";
import styles from "./link.module.css";
import { Messages } from "./Messages";

const TABS = [
  { id: "events", label: "Events" },
  { id: "messages", label: "Messages" },
] as const;

/** What has happened, and what goes over the cable. There is something to read even without a connection. */
export default function LinkPage() {
  const [tab, setTab] = useQueryParam<(typeof TABS)[number]["id"]>("tab", "events");
  return (
    <Page title="Link" detail="What has happened, and what goes over the cable">
      <div className={styles.page}>
        <Connection />
        <div className={styles.main}>
          <Tabs label="What to show" className={styles.tabs} tabs={TABS} active={tab} onChange={setTab} />
          {tab === "messages" ? <Messages /> : <Events />}
        </div>
      </div>
    </Page>
  );
}
