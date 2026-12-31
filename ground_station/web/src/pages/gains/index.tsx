import { useState } from "react";
import { Button, Notice, Page, RefreshIcon } from "@studio/ui";
import { NothingConnected, useConnected } from "@/app/NothingConnected";
import { CommandButton, useLive } from "@/live";
import { gainsText, isLinked, nameOf, onBoard, revert, sameOnBoth, useEdit, wantedOf } from "./edit";
import styles from "./gains.module.css";
import { Picture } from "./Picture";
import { Sets } from "./Sets";
import { Table } from "./Table";

/** The gains with which the flight computer steers. */
export default function GainsPage() {
  const connected = useConnected();
  const info = useLive((s) => s.gains);
  const mount = useLive((s) => ({ kind: s.servos.mount.kind, limit: s.servos.mount.limit }));
  const { draft, linked } = useEdit();
  const [left, setLeft] = useState("");
  const board = info && onBoard(info);
  if (!connected || !info || !mount) return <NothingConnected />;

  const wanted = board && wantedOf(board, draft);
  const lost = info.forgotten && JSON.stringify(info.forgotten) !== left ? info.forgotten : null;
  return (
    <Page
      title="Gains"
      detail="How the flight computer turns a tilt into an angle of the nozzle, separately for x and y."
      actions={
        <CommandButton name="read_gains" icon={RefreshIcon}>
          Read again
        </CommandButton>
      }
    >
      <div className={styles.page}>
        <div className={styles.main}>
          {lost && (
            <div className={styles.lost}>
              <Notice
                tone="warn"
                actions={
                  <>
                    <CommandButton name="write_gains" args={lost}>
                      Write them again
                    </CommandButton>
                    <Button variant="quiet" onClick={() => setLeft(JSON.stringify(lost))}>
                      Leave it
                    </Button>
                  </>
                }
              >
                <strong>The board has forgotten its gains, as it does when it is switched off.</strong>
                <br />
                Before that it had {named(lost, nameOf(lost, info.sets))}
              </Notice>
            </div>
          )}
          <Table board={board} wanted={wanted} limit={mount.limit} onWritten={revert} />
          <Picture board={board} wanted={wanted} mount={mount} linked={wanted !== null && isLinked(wanted, linked)} />
        </div>
        <Sets board={board} wanted={wanted} info={info} />
      </div>
    </Page>
  );
}

function named(axes: NonNullable<ReturnType<typeof onBoard>>, name: string | null) {
  if (name) return `the set “${name}”.`;
  return <span className="num">{sameOnBoth(axes, axes.x) ? gainsText(axes.x) : `X: ${gainsText(axes.x)}, Y: ${gainsText(axes.y)}`}</span>;
}
