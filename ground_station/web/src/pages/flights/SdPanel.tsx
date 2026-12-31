import { useEffect, useRef, useState } from "react";
import { cx } from "@studio/lib/dom";
import { Button, DownloadIcon, EmptyState, Notice, Panel, Progress, RefreshIcon, SuccessIcon } from "@studio/ui";
import type { SdCard, SdFile } from "@/api/types";
import { navigate } from "@/app/router";
import { fileSize } from "@/domain/format";
import { CommandButton, run, useCommand, useLive } from "@/live";
import styles from "./flights.module.css";
import { full } from "./words";

/** The board sets aside this much for a log and gives back the rest when the flight is over, bytes. */
const RESERVED = 64 * 1024 * 1024;

const NO_CARD: SdCard = { files: null, busy: null, transfer: null, error: null };

/** The logs on the SD card of the board, and fetching them. The station does the work and goes on when this page is left. */
export function SdPanel() {
  const { files, busy, transfer, error } = useLive((s) => s.sd) ?? NO_CARD;
  const list = useCommand("sd_list");
  const download = useCommand("sd_download");
  /** The log that was asked for last: it can be tried again, or opened. */
  const [last, setLast] = useState<string | null>(null);
  const fetch = (file: SdFile) => {
    setLast(file.name);
    void download.run({ index: file.index });
  };
  const wanted = files?.find((file) => file.name === last && file.flight === null);
  const listing = busy === "listing" || list.busy;
  const again = wanted && download.refusal === null ? () => fetch(wanted) : !files && list.refusal === null ? () => void list.run() : null;
  const canceled = busy === "downloading" && !transfer;
  const note = canceled ? "Canceled. The board still sends the rest of the log, which is thrown away." : busy === null ? download.refusal : null;
  // A refusal that comes with the answer is in `error` as well, unless the station never asked the board.
  const cut = useCutOff(files, transfer);
  const problem = error ?? cut ?? [list.result, download.result].find((result) => result && !result.ok)?.message;
  return (
    <Panel
      title="SD card" flush
      actions={
        files && (
          <CommandButton name="sd_list" size="sm" variant="quiet" icon={RefreshIcon} unless={listing ? "The list is being read." : null}>
            Read again
          </CommandButton>
        )
      }
    >
      <div className={styles.card}>
        {problem && busy === null && (
          <Notice tone="danger" actions={again && <Button size="sm" onClick={again}>Try again</Button>}>
            {full(problem)}
          </Notice>
        )}
        {files === null ? (
          <EmptyState
            title={listing ? "Reading the card" : "The list has not been read yet"}
            actions={
              <Button icon={RefreshIcon} busy={listing} disabled={list.refusal !== null} onClick={() => void list.run()}>
                Read the card
              </Button>
            }
          >
            {listing ? (
              "The board stops everything else for a few seconds meanwhile."
            ) : (
              full(list.refusal ?? "The flight computer logs every flight on its SD card, with far more samples than it sends")
            )}
          </EmptyState>
        ) : files.length === 0 ? (
          <EmptyState title="There is no log on the card yet">The flight computer begins one when it is armed.</EmptyState>
        ) : (
          <>
            {note && <p className={styles.cardNote}>{full(note)}</p>}
            <ul aria-label="Logs on the SD card">
              {[...files].reverse().map((file) => (
                <li key={file.index} className={styles.log}>
                  <span className={cx("num", styles.logName)}>{file.name}</span>
                  <span className={styles.logAbout}>
                    <span className="num">{fileSize(file.size)}</span>
                    {file.flight ? (
                      <span className={styles.here} data-new={file.name === last || undefined}>
                        <SuccessIcon size={13} />
                        On this computer
                      </span>
                    ) : (
                      file.size === RESERVED && <span>Not closed: the power went first. The flight is in it all the same.</span>
                    )}
                  </span>
                  <span className={styles.logAction}>
                    {file.flight ? (
                      <Button size="sm" onClick={() => navigate("flights", [file.flight!])}>
                        Open
                      </Button>
                    ) : transfer?.index === file.index ? (
                      <Button size="sm" onClick={() => void run("sd_cancel")}>
                        Cancel
                      </Button>
                    ) : (
                      <Button size="sm" icon={DownloadIcon} disabled={download.refusal !== null || busy !== null} onClick={() => fetch(file)}>
                        Download
                      </Button>
                    )}
                  </span>
                  {transfer?.index === file.index && <Transfer {...transfer} />}
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    </Panel>
  );
}

/** The station forgets the card together with the connection, and with it a download that was under way. */
function useCutOff(files: SdCard["files"], transfer: SdCard["transfer"]): string | null {
  const [cut, setCut] = useState<string | null>(null);
  const running = useRef<string | null>(null);
  const name = transfer?.name ?? null;
  const known = files !== null;
  useEffect(() => {
    if (known) setCut(null);
    else if (running.current) setCut(`${running.current}: the connection was lost during the download. Read the card and start it again.`);
    running.current = name;
  }, [known, name]);
  return cut;
}

function Transfer({ name, received, size, rate }: NonNullable<SdCard["transfer"]>) {
  const left = rate > 0 ? Math.ceil((size - received) / rate) : null;
  return (
    <div className={styles.transfer}>
      <Progress value={size > 0 ? received / size : null} label={`Download of ${name}`} />
      <span className="num">
        {fileSize(received)} of {fileSize(size)}
      </span>
      <span className="num">{rate > 0 ? `${fileSize(rate)}/s` : ""}</span>
      <span className="num">{left === null ? "" : `${left} s left`}</span>
    </div>
  );
}
