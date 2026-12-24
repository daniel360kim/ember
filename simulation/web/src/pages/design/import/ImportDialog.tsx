import { useEffect, useRef, useState } from "react";
import type { FieldError, VehicleImport } from "../../../api/types";
import { ApiError, api, errorMessage } from "../../../api/client";
import { placeName } from "../../../lib/path";
import { Dialog, FileDrop, Notice, Progress } from "../../../ui";
import { closeDialog, expectImport } from "../design";
import styles from "./import.module.css";
import { Review, type Destination } from "./Review";

const ACCEPT = [".ork", ".yaml", ".yml", ".step", ".stp", ".iges", ".igs", ".brep", ".stl", ".obj", ".3mf", ".glb", ".ply"];

const CAD = /\.(step|stp|iges|igs|brep|stl|obj|3mf|glb|ply)$/i;

type Phase =
  | { step: "choose"; problem?: { file: string; message: string; errors: readonly FieldError[] } }
  | { step: "read"; file: File }
  | { step: "review"; file: File; found: VehicleImport };

interface ImportDialogProps extends Destination {
  /** Read at once, for a file that was dropped on the page. */
  file?: File;
}

/** Brings a vehicle from a file. It shows what was understood before anything changes. */
export function ImportDialog({ file: first, stage, onSelect }: ImportDialogProps) {
  const [phase, setPhase] = useState<Phase>({ step: "choose" });
  const read = async (file: File, configuration?: string) => {
    setPhase({ step: "read", file });
    try {
      setPhase({ step: "review", file, found: await api.vehicles.import(file, configuration) });
    } catch (error) {
      setPhase({ step: "choose", problem: { file: file.name, message: errorMessage(error), errors: error instanceof ApiError ? error.errors : [] } });
    }
  };
  useEffect(expectImport, []);
  const dropped = useRef(first);
  useEffect(() => {
    if (!dropped.current) return;
    void read(dropped.current);
    dropped.current = undefined;
  }, []);

  if (phase.step === "review") return <Review {...phase} stage={stage} onSelect={onSelect} onAgain={() => setPhase({ step: "choose" })} onConfiguration={(name) => void read(phase.file, name)} />;
  return (
    <Dialog title="Import a vehicle" width={560} onClose={closeDialog}>
      {phase.step === "read" ? (
        <div className={styles.reading}>
          <p>Reading {phase.file.name}</p>
          <Progress value={null} label={`Reading ${phase.file.name}`} />
          {CAD.test(phase.file.name) && <p className={styles.hint}>A large CAD assembly can take a minute: its axis, skin and fins are found in the shape.</p>}
        </div>
      ) : (
        <div className={styles.choose}>
          {phase.problem && (
            <Notice tone="danger">
              {!phase.problem.message.includes(phase.problem.file) && `${phase.problem.file} could not be read. `}
              {phase.problem.errors.length === 0 && phase.problem.message}
              {phase.problem.errors.length > 0 && (
                <ul>
                  {phase.problem.errors.slice(0, 5).map((e) => (
                    <li key={e.path + e.message}>
                      {placeName(null, e.path)} <span className="dim">{e.message}</span>
                    </li>
                  ))}
                </ul>
              )}
            </Notice>
          )}
          <FileDrop accept={ACCEPT} label="Drop a file here, or click to choose one" hint="OpenRocket design, CAD model, or a vehicle file of any version of Ember" onFiles={([file]) => file && void read(file)} />
          <dl className={styles.formats}>
            <dt>.ork</dt>
            <dd>Parts, materials, motors and recovery of one flight configuration</dd>
            <dt>.step, .iges, .brep</dt>
            <dd>Exact shape and the names of the parts, to give them materials or weighed masses</dd>
            <dt>.stl, .obj, .3mf, .glb</dt>
            <dd>The shape as triangles; best closed and without decoration</dd>
            <dt>.yaml</dt>
            <dd>Ember vehicles, also those of the first simulator</dd>
          </dl>
        </div>
      )}
    </Dialog>
  );
}
