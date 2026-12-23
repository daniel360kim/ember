import { download, slug } from "../../lib/dom";
import { Button, CopyIcon, DownloadIcon, toast } from "../../ui";
import styles from "./runs.module.css";

/** The settings that reproduce a run. */
export function ConfigView({ config, name }: { config: Record<string, unknown>; name: string }) {
  const text = JSON.stringify(config, null, 2);
  return (
    <>
      <div className={styles.metricsBar}>
        <Button size="sm" icon={CopyIcon} onClick={() => void navigator.clipboard.writeText(text).then(() => toast.success("Configuration copied"), (e: unknown) => toast.error("Could not copy", e))}>
          Copy as JSON
        </Button>
        <Button size="sm" icon={DownloadIcon} onClick={() => download(text, `${slug(name)}.json`)}>
          Download
        </Button>
      </div>
      <div className={styles.tree}>
        {Object.entries(config).map(([key, value]) => (
          <Node key={key} name={key} value={value} open={!isLarge(value)} />
        ))}
      </div>
    </>
  );
}

const isLarge = (value: unknown): boolean => JSON.stringify(value).length > 700;

function Node({ name, value, open }: { name: string; value: unknown; open: boolean }) {
  if (value === null || typeof value !== "object" || isShort(value)) {
    return (
      <div className={styles.leaf}>
        <span className={styles.key}>{name}:</span> {plain(value)}
      </div>
    );
  }
  const entries = Object.entries(value);
  const title = (value as { name?: unknown; type?: unknown }).name || (value as { type?: unknown }).type;
  return (
    <details open={open}>
      <summary>
        <span className={styles.key}>{name}:</span> {typeof title === "string" ? title : <span className={styles.key}>{Array.isArray(value) ? `${entries.length} entries` : ""}</span>}
      </summary>
      {entries.map(([key, child]) => (
        <Node key={key} name={key} value={child} open={!isLarge(child)} />
      ))}
    </details>
  );
}

/** Lists of plain values, such as layer sizes, read best on one line. */
const isShort = (value: object): boolean => Array.isArray(value) && value.every((v) => v === null || typeof v !== "object") && JSON.stringify(value).length < 80;

const plain = (value: unknown): string => (typeof value === "string" ? value || '""' : JSON.stringify(value));
