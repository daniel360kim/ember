import { useQueryParam } from "../../../app/router";
import type { Ranked } from "./ranking";

/** The controller looked at: the one that was clicked, else the winner. */
export function usePicked(all: readonly Ranked[]): [Ranked | undefined, (name: string) => void] {
  const [name, pick] = useQueryParam<string>("pick", "");
  return [all.find((r) => r.contender.name === name) ?? all[0], pick];
}
