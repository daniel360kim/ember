import { useRef, useState, type DragEvent } from "react";
import { UploadIcon } from "./icons";
import styles from "./status.module.css";
import { toast } from "./Toasts";

interface FileDropProps {
  /** Accepted extensions with the dot: [".yaml", ".ork"]. */
  accept: string[];
  onFiles: (files: File[]) => void;
  /** What to drop: "Drop a rocket file here". */
  label: string;
  hint?: string;
  multiple?: boolean;
  busy?: boolean;
}

/** Drop target that is also a button for choosing files. */
export function FileDrop({ accept, onFiles, label, hint, multiple = false, busy = false }: FileDropProps) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  const take = (files: File[]) => {
    const fitting = files.filter((f) => accept.some((ending) => f.name.toLowerCase().endsWith(ending)));
    if (fitting.length < files.length) toast.warning(`Only ${accept.join(", ")} files can be opened here`);
    if (fitting.length) onFiles(multiple ? fitting : fitting.slice(0, 1));
  };
  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setOver(false);
    if (!busy) take([...event.dataTransfer.files]);
  };

  return (
    <button
      type="button"
      className={styles.drop}
      data-over={over || undefined}
      disabled={busy}
      onClick={() => input.current!.click()}
      onDragOver={(event) => {
        event.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
    >
      <UploadIcon size={20} strokeWidth={1.1} />
      <span>{busy ? "Reading the file" : label}</span>
      <span className={styles.dropHint}>{hint ?? accept.join("  ")}</span>
      <input
        ref={input}
        type="file"
        hidden
        accept={accept.join(",")}
        multiple={multiple}
        onClick={(event) => event.stopPropagation()}
        onChange={(event) => {
          take([...(event.target.files ?? [])]);
          event.target.value = ""; // choosing the same file again should work
        }}
      />
    </button>
  );
}
