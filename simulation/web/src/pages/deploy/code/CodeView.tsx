import { useState } from "react";
import type { DeployTarget, PolicyExport } from "../../../api/types";
import { saveFile } from "../../../domain/exports";
import { sentence } from "../../../lib/format";
import { Button, CopyIcon, DownloadIcon, EmptyState, ErrorIcon, Notice, Segmented, Tabs, tip, useCommands } from "../../../ui";
import type { Candidate } from "../board";
import { useExported } from "../data";
import styles from "../deploy.module.css";
import { usePage } from "../page";
import { copy, Installing } from "./Installing";
import { Interface } from "./Interface";
import { Listing } from "./Listing";
import { Refused } from "./Refused";

const TARGETS: { value: DeployTarget; label: string; hint: string }[] = [
  { value: "cpp", label: "C++", hint: "For the Controller interface of the firmware" },
  { value: "onnx", label: "ONNX", hint: "For other programs and other computers" },
  { value: "torchscript", label: "TorchScript", hint: "For programs that use PyTorch" },
];

function useFiles(policy: Candidate) {
  const target = usePage((s) => s.target);
  const className = usePage((s) => s.className);
  return { target, className, ...useExported(policy, target, className) };
}

/** Downloads everything that was exported. */
export function DownloadAll({ policy }: { policy: Candidate }) {
  const { data, stale } = useFiles(policy);
  const ready = data !== null && !stale;
  const download = () => data!.files.forEach(saveFile);
  useCommands([{ id: "deploy.download", section: "Deploy", title: "Download the exported files", icon: DownloadIcon, keys: "mod+enter", disabled: !ready, run: download }]);
  return (
    <span {...tip(ready ? data.files.map((f) => f.name).join(" and ") : undefined, { keys: ready ? "mod+enter" : undefined })}>
      <Button variant="primary" icon={DownloadIcon} disabled={!ready} onClick={download}>
        {data && data.files.length > 1 ? "Download both" : "Download"}
      </Button>
    </span>
  );
}

interface CodeViewProps {
  policy: Candidate;
  /** Why the flight computer cannot run it. Other computers can. */
  obstacle?: string | null;
  onRehearse: () => void;
}

/** The policy as files for another computer: to read, to take along, and where they go. */
export function CodeView({ policy, obstacle, onRehearse }: CodeViewProps) {
  const { target, className, data, error, stale, reload } = useFiles(policy);
  return (
    <div className={styles.code}>
      <div className={styles.toolbar}>
        <Segmented label="Kind of file" size="sm" options={TARGETS} value={target} onChange={(next) => usePage.setState({ target: next })} />
        {data && stale && !error && <span className="dim">Writing it again as {className}</span>}
      </div>
      {error && data && <Notice tone="danger">{sentence(error.message)}</Notice>}
      {data ? (
        <Files exported={data} policy={policy} className={className} onRehearse={onRehearse} />
      ) : target === "cpp" && obstacle ? (
        <Refused obstacle={obstacle} />
      ) : error ? (
        <EmptyState icon={ErrorIcon} title="The policy could not be exported" actions={<Button onClick={reload}>Try again</Button>}>
          {sentence(error.message)}
        </EmptyState>
      ) : (
        <EmptyState title="Exporting">Before anybody gets to see it, it has to give the same answers as the network to the readings of many flights. That takes some seconds.</EmptyState>
      )}
    </div>
  );
}

interface FilesProps {
  exported: PolicyExport;
  policy: Candidate;
  className: string;
  onRehearse: () => void;
}

function Files({ exported, ...more }: FilesProps) {
  const { files, report } = exported;
  const [chosen, choose] = useState(0);
  const file = files[chosen] ?? files[0]!;
  if (file.text === undefined) return <Interface exported={exported} />;
  return (
    <div className={styles.codeBody}>
      <div className={styles.source}>
        <div className={styles.sourceHead}>
          <Tabs label="Files" tabs={files.map((f, i) => ({ id: String(i), label: f.name }))} active={String(files.indexOf(file))} onChange={(id) => choose(Number(id))} />
          <Button size="sm" variant="quiet" icon={CopyIcon} onClick={() => copy(file.text!, file.name)}>
            Copy
          </Button>
          <Button size="sm" variant="quiet" icon={DownloadIcon} onClick={() => saveFile(file)}>
            Download
          </Button>
        </div>
        <Listing key={file.name} text={file.text} label={file.name} />
      </div>
      {report.target === "cpp" && <Installing exported={exported} {...more} />}
    </div>
  );
}
