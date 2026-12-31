import { plural } from "@studio/lib/format";
import { toast } from "@studio/ui";

/** Puts text on the clipboard and says what it was. */
export async function copy(text: string, count: number, what: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
    toast.success(`${plural(count, what)} copied`);
  } catch (error) {
    toast.error("The browser did not allow copying", error);
  }
}
