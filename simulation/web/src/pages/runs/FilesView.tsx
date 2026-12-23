import { useState } from "react";
import { api } from "../../api/client";
import type { RunDetail } from "../../api/types";
import { useQuery } from "../../state/query";
import { DownloadIcon, EmptyState, FileIcon, SplitPane, TrainIcon } from "../../ui";
import styles from "./runs.module.css";

const TEXT = /\.(txt|log|json|jsonl|ya?ml|csv|md|h|hpp|cpp|c|py|toml|ini|eng|rse)$/i;
const IMAGE = /\.(png|jpe?g|svg|gif|webp)$/i;

/** Files a run left behind, with a preview of those that can be read. */
export function FilesView({ detail }: { detail: RunDetail }) {
  const { artifacts, checkpoints, info } = detail;
  const [chosen, setChosen] = useState(artifacts[0] ?? null);
  if (artifacts.length === 0 && checkpoints.length === 0) return <EmptyState icon={FileIcon} title="This run left no files" />;
  return (
    <SplitPane id="runs.files" size={240} min={160}>
      {[
        <div key="list">
          {artifacts.map((path) => (
            <button key={path} type="button" className={styles.fileLink} aria-current={path === chosen || undefined} onClick={() => setChosen(path)}>
              <FileIcon size={14} />
              <span className="truncate">{path}</span>
            </button>
          ))}
          {checkpoints.map((name) => (
            <button key={name} type="button" className={styles.fileLink} disabled title={`runs/${info.id}/checkpoints/${name}`}>
              <TrainIcon size={14} />
              <span className="truncate">checkpoints/{name}</span>
            </button>
          ))}
        </div>,
        chosen ? <Preview key={chosen} run={info.id} path={chosen} /> : <EmptyState key="none" title="Checkpoints are used from the training and control pages" />,
      ]}
    </SplitPane>
  );
}

function Preview({ run, path }: { run: string; path: string }) {
  const url = api.runs.artifactUrl(run, path);
  const { data, error } = useQuery(TEXT.test(path) ? `artifact:${run}/${path}` : null, () => api.runs.artifactText(run, path));
  return (
    <div className={styles.preview}>
      <div className={styles.previewHead}>
        <span className="truncate">{path}</span>
        <a href={url} download={path.split("/").pop()}>
          <DownloadIcon size={13} style={{ verticalAlign: "-2px" }} /> Download
        </a>
      </div>
      <div className={styles.previewBody}>
        {IMAGE.test(path) ? (
          <img src={url} alt={path} />
        ) : TEXT.test(path) ? (
          <pre>{error ? error.message : (data ?? "Loading")}</pre>
        ) : (
          <EmptyState icon={FileIcon} title="No preview for this kind of file" />
        )}
      </div>
    </div>
  );
}
