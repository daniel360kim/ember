import { Button, Notice, Page, SplitPane, UploadIcon } from "@studio/ui";
import { navigate, useRoute } from "@/app/router";
import { DropZone, useAdding, usePicker } from "./AddFiles";
import { FlightView } from "./FlightView";
import styles from "./flights.module.css";
import { ListView } from "./ListView";
import { SdPanel } from "./SdPanel";
import { useFlights } from "./useFlights";

/** Everything that was recorded, the logs on the SD card, and one flight in detail. */
export default function FlightsPage() {
  const { args } = useRoute();
  const list = useFlights();
  const adding = useAdding((added) => {
    void list.reload();
    if (added.length === 1) navigate("flights", [added[0]!.id]);
  });
  const { pick, input } = usePicker((files) => void adding.add(files));
  const [open] = args;
  const problems = adding.problems.length > 0 && (
    <Notice tone="danger" actions={<Button size="sm" variant="quiet" onClick={adding.forget}>Close</Button>}>
      {adding.problems.map((problem) => (
        <p key={problem}>{problem}</p>
      ))}
    </Notice>
  );
  return (
    <DropZone onFiles={(files) => void adding.add(files)}>
      {input}
      {open ? (
        <>
          {problems}
          <FlightView key={open} id={open} list={list} />
        </>
      ) : (
        <Page
          title="Flights"
          actions={
            <Button icon={UploadIcon} busy={adding.busy !== null} onClick={pick}>
              Open a file
            </Button>
          }
        >
          <div className={styles.page}>
            {problems}
            <div className={styles.columns}>
              <SplitPane id="flights.card" fixed="second" size={320} min={260} max={520}>
                <ListView {...list} />
                <SdPanel />
              </SplitPane>
            </div>
          </div>
        </Page>
      )}
    </DropZone>
  );
}
