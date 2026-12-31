import { useEffect } from "react";
import { calloutsBetween, momentOf, remembered, type Moment } from "../live/callouts";
import { liveness, onLiveness } from "../live/liveness";
import { useLiveStore } from "../live/store";
import { useSettings } from "./settings";

export const canSpeak = (): boolean => typeof speechSynthesis !== "undefined";

function say(text: string): void {
  const words = new SpeechSynthesisUtterance(text);
  words.lang = "en-GB";
  speechSynthesis.speak(words);
}

/** Says aloud what happens, when that is wanted. Mounted once by the shell. */
export function useCallouts(): void {
  const on = useSettings((s) => s.callouts);
  useEffect(() => {
    if (!on || !canSpeak()) return;
    let before: Moment | null = null;
    let session = useLiveStore.getState().session;
    const look = () => {
      const { state, session: current } = useLiveStore.getState();
      if (!state || state.link.status === "closed") return void (before = null);
      if (current !== session) before = null; // another board
      session = current;
      const now = momentOf(state, liveness());
      calloutsBetween(before, now).forEach(say);
      before = remembered(before, now);
    };
    look();
    const stops = [useLiveStore.subscribe(look), onLiveness(look)];
    return () => {
      stops.forEach((stop) => stop());
      speechSynthesis.cancel();
    };
  }, [on]);
}
