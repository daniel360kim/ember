import { useMemo } from "react";
import type { VehicleSpec } from "../../../api/specs";
import type { Analysis } from "../../../api/types";
import { SideView } from "../../../domain/SideView";
import { useLasting } from "../../../state/query";
import { useRunVehicle, type VehicleMesh } from "../../../state/vehicle";
import styles from "./study.module.css";

export interface Shape {
  mesh: VehicleMesh;
  analysis: Analysis | null;
}

/** Shape of a design. While that of another one is loading, the last one stays. */
export function useShape(vehicle: VehicleSpec, owner: string): Shape | null {
  const { mesh, analysis, error } = useRunVehicle(vehicle);
  const data = useMemo((): Shape | null => mesh && { mesh, analysis }, [mesh, analysis]);
  return useLasting({ data, error, loading: false }, owner).data;
}

/** The rocket as it is and a design from a study beside each other, at the same scale. */
export function Shapes({ before, after, title }: { before: Shape | null; after: Shape | null; title: string }) {
  const drawing = (name: string, shape: Shape | null, other: Shape | null) => (
    <figure className={styles.shape}>
      <figcaption className="section">{name}</figcaption>
      {shape && <SideView mesh={shape.mesh} analysis={shape.analysis} against={other?.mesh} />}
    </figure>
  );
  return (
    <>
      {drawing("As it is", before, after)}
      {drawing(title, after, before)}
    </>
  );
}
