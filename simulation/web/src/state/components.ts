import type { VehicleSpec } from "../api/specs";

/**
 * Per stage, the name under which the server lists a component (mesh, stations, mass items)
 * by its name in the document. Names are unique inside a stage; one that a stage above has
 * used already gets its own stage in front. Mirrors ember_sim.geometry.component_names.
 */
export function componentNames(spec: VehicleSpec): Record<string, string>[] {
  const taken = new Set<string>();
  const claim = (name: string, stage: string): string => {
    const long = `${stage}/${name}`;
    let unique = taken.has(name) ? long : name;
    for (let k = 2; taken.has(unique); k++) unique = `${long} ${k}`;
    taken.add(unique);
    return unique;
  };
  return spec.stages.map((stage) => Object.fromEntries([...stage.body, ...stage.parts, ...stage.motors].map((c) => [c.name, claim(c.name, stage.name)])));
}
