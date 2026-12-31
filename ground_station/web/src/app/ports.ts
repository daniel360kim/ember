import { useCallback, useEffect, useState } from "react";
import { equal } from "@studio/lib/equal";
import { api, errorMessage } from "../api/client";
import type { ConnectRequest, Port } from "../api/types";

const RENEW_MS = 2000;

/** Flight computers first, the rest in the order of the operating system. */
export const inOrder = (ports: readonly Port[]): Port[] => [...ports.filter((p) => p.board), ...ports.filter((p) => !p.board)];

/** What is plugged in, looked up every 2 s while the component is mounted. Null before the first answer. */
export function usePorts(): Port[] | null {
  const [ports, setPorts] = useState<Port[] | null>(null);
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    const left = new AbortController();
    const look = async () => {
      try {
        const found = inOrder(await api.ports(left.signal));
        setPorts((before) => (equal(before, found) ? before : found));
      } catch {
        // The connection button says that the program does not answer.
      }
      if (!left.signal.aborted) timer = setTimeout(() => void look(), RENEW_MS);
    };
    void look();
    return () => {
      left.abort();
      clearTimeout(timer);
    };
  }, []);
  return ports;
}

export interface Connect {
  /** What is being opened, by port, or "sim". */
  busy: string | null;
  /** Why the last one could not be opened, to be shown where it was pressed. */
  problem: { at: string; why: string } | null;
  /** Resolves to whether it worked. */
  open: (to: ConnectRequest) => Promise<boolean>;
}

const nameOf = (to: ConnectRequest): string => (to.source === "serial" ? to.port : to.source);

/** Opens a connection and remembers why it failed. */
export function useConnect(): Connect {
  const [busy, setBusy] = useState<string | null>(null);
  const [problem, setProblem] = useState<Connect["problem"]>(null);
  const open = useCallback(async (to: ConnectRequest) => {
    setBusy(nameOf(to));
    setProblem(null);
    try {
      await api.connect(to);
      return true;
    } catch (error) {
      setProblem({ at: nameOf(to), why: errorMessage(error) });
      return false;
    } finally {
      setBusy(null);
    }
  }, []);
  return { busy, problem, open };
}
