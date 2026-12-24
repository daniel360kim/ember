import { expect, test } from "vitest";
import { conditionCount, conditionProblems, conditionsText, firstConditions, limitsOf, missingTools, runConfig, solverInfo, SOLVERS, sourceName, suggestedName, switchSolver, type RunSetup } from "./solvers";

const setup = (rest: Partial<RunSetup>) => ({ solver: "panel", machs: [0.1], alphas_deg: [0, 4], phis_deg: [0], ...rest }) as RunSetup;
const problems = (solver: RunSetup["solver"], rest: Partial<RunSetup>) => conditionProblems(setup({ solver, ...rest })).map((e) => e.path);

test("conditions a solver cannot handle are caught before the run starts", () => {
  expect(problems("panel", {})).toEqual([]);
  expect(problems("panel", { machs: [0.3, 1.2], alphas_deg: [0, 45] })).toEqual(["machs", "alphas_deg"]);
  expect(problems("su2_axisymmetric", {})).toEqual(["alphas_deg"]);
  expect(problems("euler", { machs: [2], alphas_deg: [-4] })).toEqual(["alphas_deg"]);
  expect(problems("auto", { machs: [0.05, 5] })).toEqual([]);
  expect(problems("euler", { machs: [0.05] })).toEqual(["machs"]); // each method has its own range
  expect(conditionProblems(setup({ solver: "lbm", machs: [0.8] }))[0]!.message).toBe("Lattice Boltzmann covers Mach 0.01 to 0.3");
});

test("every solver starts with conditions it can solve", () => {
  for (const solver of SOLVERS) for (const top of [0.1, 0.9]) expect(conditionProblems({ solver: solver.id, ...firstConditions(solver, top) })).toEqual([]);
});

test("the methods of the built-in solver share one entry", () => {
  expect(solverInfo("lbm")).toBe(solverInfo("auto"));
  expect(sourceName("lbm")).toBe("Lattice Boltzmann");
  expect(sourceName("my_tunnel")).toBe("My tunnel");
});

test("what a number leaves out depends on where it comes from, not on what was asked for", () => {
  expect(limitsOf("auto", "euler")).toBe(limitsOf("su2_3d", "su2-euler"));
  expect(limitsOf("su2_axisymmetric", "su2-rans")).toMatch(/^The body alone.*Turbulent/);
  expect(limitsOf("auto", "tunnel")).toBe("");
});

test("tools are only missing once it is known what there is", () => {
  const su2 = solverInfo("su2_3d");
  expect(missingTools(su2, undefined)).toEqual([]);
  expect(missingTools(su2, { cad: true, gmsh: true, su2: false, compiler: true, onnx: true, gymnasium: true })).toEqual(["su2"]);
});

test("conditions in words", () => {
  expect(conditionsText([0.1], [0, 2, 4])).toBe("Mach 0.1, 0 to 4°");
  expect(conditionsText([0.3, 0.1], [0])).toBe("Mach 0.1 to 0.3, 0°");
  expect(conditionsText([0.3, 0.1], [0, 8], true)).toBe("M 0.1–0.3, 0–8°");
  expect(conditionsText(undefined, undefined)).toBe("");
  expect(suggestedName(setup({}), "Atlas")).toBe("Atlas, Panel method");
  expect(conditionCount(setup({ machs: [0.1, 0.2] }))).toBe(4);
  expect(conditionCount(setup({ machs: [0.1, 0.2], phis_deg: [0, 45] }))).toBe(6); // 0° counts for both roll angles
});

test("another solver brings its own suggestion unless the conditions were chosen", () => {
  const fresh = setup({ name: "", machs: [0.1], alphas_deg: [0, 2, 4] });
  expect(switchSolver(fresh, solverInfo("su2_axisymmetric"), 0.1)).toMatchObject({ solver: "su2_axisymmetric", alphas_deg: [0] });
  const chosen = { ...fresh, alphas_deg: [0, 7] };
  const there = switchSolver(chosen, solverInfo("su2_axisymmetric"), 0.1);
  expect(there.alphas_deg).toEqual([0, 7]); // kept for the way back
  expect(runConfig(there, "Atlas")).toMatchObject({ alphas_deg: [0], phis_deg: [0], name: "Atlas, SU2, body alone" });
  expect(runConfig({ ...chosen, name: " mine " }, "Atlas")).toMatchObject({ alphas_deg: [0, 7], name: "mine" });
});
