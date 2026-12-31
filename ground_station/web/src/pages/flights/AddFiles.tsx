import { useCallback, useRef, useState, type DragEvent, type ReactNode } from "react";
import { UploadIcon } from "@studio/ui";
import { api, errorMessage } from "@/api/client";
import type { FlightInfo } from "@/api/types";
import styles from "./flights.module.css";

const ENDINGS = [".bin", ".embr"];
const isLog = (file: File): boolean => ENDINGS.some((ending) => file.name.toLowerCase().endsWith(ending));

export interface Adding {
  /** Name of the file that is being read. */
  busy: string | null;
  /** What went wrong, one line for each file. */
  problems: readonly string[];
  forget: () => void;
  add: (files: readonly File[]) => Promise<void>;
}

/** Copies files into the folder of the flights. `onAdded` hears of those that were readable. */
export function useAdding(onAdded: (flights: FlightInfo[]) => void): Adding {
  const [busy, setBusy] = useState<string | null>(null);
  const [problems, setProblems] = useState<readonly string[]>([]);
  const add = async (files: readonly File[]) => {
    if (busy !== null || files.length === 0) return;
    const [added, failed]: [FlightInfo[], string[]] = [[], []];
    setProblems([]);
    for (const file of files) {
      setBusy(file.name);
      try {
        if (!isLog(file)) throw new Error("Only recordings (.embr) and logs of the SD card (.bin) can be opened here.");
        added.push(await api.flights.add(file));
      } catch (error) {
        failed.push(`${file.name}: ${errorMessage(error)}`);
      }
    }
    setBusy(null);
    setProblems(failed);
    if (added.length > 0) onAdded(added);
  };
  return { busy, problems, forget: useCallback(() => setProblems([]), []), add };
}

/** A hidden field for files and the function that opens it. */
export function usePicker(onFiles: (files: File[]) => void): { pick: () => void; input: ReactNode } {
  const field = useRef<HTMLInputElement>(null);
  return {
    pick: () => field.current?.click(),
    input: (
      <input
        ref={field} type="file" hidden multiple accept={ENDINGS.join(",")} aria-label="Open a file"
        onChange={(event) => {
          onFiles([...(event.target.files ?? [])]);
          event.target.value = ""; // choosing the same file again should work
        }}
      />
    ),
  };
}

/** Takes files that are dropped anywhere on what is inside. */
export function DropZone({ onFiles, children }: { onFiles: (files: File[]) => void; children: ReactNode }) {
  /** Entering a child leaves its parent, so the page counts. */
  const depth = useRef(0);
  const [over, setOver] = useState(false);
  const carriesFiles = (event: DragEvent) => event.dataTransfer.types.includes("Files");
  const leave = () => {
    depth.current = 0;
    setOver(false);
  };
  return (
    <div
      className={styles.dropZone}
      onDragEnter={(event) => {
        if (!carriesFiles(event)) return;
        depth.current++;
        setOver(true);
      }}
      onDragOver={(event) => carriesFiles(event) && event.preventDefault()}
      onDragLeave={(event) => carriesFiles(event) && --depth.current <= 0 && leave()}
      onDrop={(event) => {
        if (!carriesFiles(event)) return;
        event.preventDefault();
        leave();
        onFiles([...event.dataTransfer.files]);
      }}
    >
      {children}
      {over && (
        <div className={styles.dropHere}>
          <UploadIcon size={28} strokeWidth={1} />
          <p>Drop recordings or SD logs to open them</p>
        </div>
      )}
    </div>
  );
}
