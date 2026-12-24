import { useState } from "react";
import { ApiError, api } from "../../../api/client";
import type { RunKind } from "../../../api/types";
import { navigate } from "../../../app/router";
import { toast } from "../../../ui";
import { usePage } from "../page";

/** Starts a job and goes to where it can be watched. */
export function useStart(kind: RunKind): { busy: boolean; start: (config: object) => Promise<void> } {
  const [busy, setBusy] = useState(false);
  const start = async (config: object) => {
    setBusy(true);
    try {
      const { id } = await api.runs.create(kind, config);
      usePage.setState({ refused: [] });
      navigate("control", [id]);
    } catch (error) {
      usePage.setState({ refused: error instanceof ApiError ? error.errors : [] });
      toast.error("The job could not be started", error, config);
    }
    setBusy(false);
  };
  return { busy, start };
}
