import { useEffect, useState } from "react";
import { useSettled } from "../../../lib/dom";
import { Field, TextField } from "../../../ui";
import { CLASS_NAME, usePage } from "../page";

const VALID = /^[A-Z][A-Za-z0-9]*$/;
/** ms without a key before the files are written again, which takes some seconds. */
const PAUSE = 700;

/** The name of the C++ class, from which the files have theirs. */
export function ClassName({ files }: { files: readonly string[] }) {
  const kept = usePage((s) => s.className);
  const [text, setText] = useState(kept);
  const settled = useSettled(text.trim() || CLASS_NAME, PAUSE);
  const valid = VALID.test(text.trim() || CLASS_NAME);
  useEffect(() => {
    if (VALID.test(settled)) usePage.setState({ className: settled });
  }, [settled]);
  return (
    <Field label="Name of the class" error={valid ? null : "Letters and digits, a capital first, as in PolicyController"} help={valid ? `The files are called ${files.join(" and ")} after it.` : undefined}>
      {(id) => <TextField id={id} size="sm" mono value={text} placeholder={CLASS_NAME} maxLength={60} invalid={!valid} onChange={setText} />}
    </Field>
  );
}
