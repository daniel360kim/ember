import { useCallback, useEffect, useRef } from "react";
import { useQueryParam } from "../../app/router";
import { useVehicle, vehicle } from "../../state/vehicle";
import type { Edit } from "./edits";
import { componentAt, follow } from "./places";

/** The selected node of the component tree, kept in the address so that other pages can link to a component. */
export function useSelection(): [path: string, select: (path: string) => void] {
  const draft = useVehicle((s) => s.draft);
  const id = useVehicle((s) => s.id);
  const [wanted, setWanted] = useQueryParam<string>("part", "");
  // What was selected last, to find it again after an undo, a revert or another change of the structure.
  const last = useRef<{ vehicle: string | null; path: string | null; name: string | null }>({ vehicle: id, path: null, name: null });

  const { vehicle: before, path: at, name } = last.current;
  const replaced = before !== null && before !== id && wanted === at;
  const path = !draft || replaced ? "" : follow(draft, wanted, wanted === at ? name : null);
  useEffect(() => {
    if (!draft) return; // still loading: a link to a component has to wait
    last.current = { vehicle: id, path, name: componentAt(draft, path)?.name ?? null };
    if (path !== wanted) setWanted(path);
  }, [draft, id, path, wanted, setWanted]);

  const select = useCallback(
    (next: string) => {
      const now = useVehicle.getState();
      last.current = { vehicle: now.id, path: next, name: now.draft && (componentAt(now.draft, next)?.name ?? null) };
      setWanted(next);
    },
    [setWanted],
  );
  return [path, select];
}

/** Applies an edit of the structure as one step to undo, and selects what it is about. */
export function useApply(select: (path: string) => void): (edit: Edit | null) => void {
  return useCallback(
    (edit) => {
      if (!edit) return;
      vehicle.edit(edit.spec);
      select(edit.path);
    },
    [select],
  );
}
