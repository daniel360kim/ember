import { useEffect, useRef, useState } from "react";
import { useLatest } from "@studio/lib/dom";
import { Button, TextArea } from "@studio/ui";
import { api, errorMessage } from "@/api/client";
import type { FlightInfo } from "@/api/types";
import styles from "./flights.module.css";
import { full } from "./words";

/** Saved after a pause in typing of this length, ms, and when the field is left. */
const PAUSE = 800;

/** What the operator wants to remember about a flight. It saves itself. */
export function Notes({ flight, onSaved }: { flight: FlightInfo; onSaved: () => void }) {
  const [text, setText] = useState(flight.notes);
  const [state, setState] = useState<"" | "Saving" | "Saved">("");
  const [error, setError] = useState<string | null>(null);
  const saved = useRef(flight.notes);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const save = async (next: string) => {
    clearTimeout(timer.current);
    if (next === saved.current) return;
    const before = saved.current;
    saved.current = next;
    setState("Saving");
    try {
      await api.flights.change(flight.id, { notes: next });
      setError(null);
      setState("Saved");
      onSaved();
    } catch (e) {
      saved.current = before;
      setState("");
      setError(errorMessage(e));
    }
  };
  const latest = useLatest(() => void save(text));
  useEffect(() => () => latest.current(), [latest]);
  return (
    <section className={styles.notes}>
      <header>
        <h2 className="section">Notes</h2>
        <span className="dim" role="status">
          {state}
        </span>
        {error && (
          <span className={styles.notSaved} role="alert">
            Not saved. {full(error)}
            <Button size="sm" onClick={() => void save(text)}>
              Try again
            </Button>
          </span>
        )}
      </header>
      <TextArea
        aria-label="Notes" placeholder="Motor, gains, wind, what was new, what broke" value={text} maxLength={20_000} onBlur={() => void save(text)}
        onChange={(next) => {
          setText(next);
          setState("");
          clearTimeout(timer.current);
          timer.current = setTimeout(() => void save(next), PAUSE);
        }}
      />
    </section>
  );
}
