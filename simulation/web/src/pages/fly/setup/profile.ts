import { api } from "../../../api/client";
import type { EnvironmentSpec } from "../../../api/specs";
import type { AtmosphereProfile } from "../../../api/types";
import { useSettled } from "../../../lib/dom";
import { useLasting, useQuery, type Query } from "../../../state/query";

/** Air against height for these settings. It follows edits after a moment and keeps the last answer until then. */
export function useProfile(environment: EnvironmentSpec): Query<AtmosphereProfile> {
  // The launch time decides which forecast is fetched and changes nothing by itself. A gust that is being typed has no height yet.
  const key = useSettled(JSON.stringify({ ...environment, datetime: null, gusts: environment.gusts.filter((gust) => gust.altitude !== null) }), 200);
  return useLasting(useQuery(`profile:${key}`, () => api.environment.profile(JSON.parse(key) as EnvironmentSpec)), "");
}
