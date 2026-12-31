import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Meta } from "../api/types";
import { useStaleness } from "../live";
import styles from "./drawer.module.css";
import { Inline } from "./Markdown";

/** Whether the assistant can be used. Null until the program has said so; asked again when it has been started again. */
export function useSetup(): Meta["assistant"] | null {
  const running = useStaleness().state !== "off";
  const [setup, setSetup] = useState<Meta["assistant"] | null>(null);
  useEffect(() => {
    if (!running) return;
    let wanted = true;
    // When this fails, the program does not answer, which is said in the top bar and next to the text field.
    api.meta().then((meta) => wanted && setSetup(meta.assistant), () => {});
    return () => void (wanted = false);
  }, [running]);
  return setup;
}

/** What is missing, and the two ways to get it. */
export function Setup({ problem }: { problem: string }) {
  return (
    <section className={styles.setup}>
      <h3>The assistant is not set up</h3>
      <p>
        <Inline text={problem} />
      </p>
      <dl>
        <dt>Claude</dt>
        <dd>ANTHROPIC_API_KEY=your key</dd>
        <dt>Another service</dt>
        <dd>ASSISTANT_PROVIDER=openai, and the lines below it in ground_station/.env.example</dd>
      </dl>
      <p className="dim">Everything else works without it.</p>
    </section>
  );
}
