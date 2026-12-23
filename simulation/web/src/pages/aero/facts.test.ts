import { expect, test } from "vitest";
import { solverFacts } from "./facts";

test("solvers report in words, what matters first, and nothing twice", () => {
  const info = {
    key: "ab12", mesh_quality: 0.81234, cells: 30321, turbulence: "sst", su2: "8.5.0", stopped: false, converged: true, warnings: ["x"], residual_drop: 8.43, force_change: 9e-6, seconds: 70.5, notes: { a: 1 }, comment: "",
  };
  expect(solverFacts({ info, reynolds: 1_160_000 })).toEqual([
    { label: "Reynolds number", text: "1.2e6" },
    { label: "Time", text: "1 min 11 s" },
    { label: "Residual fell by", text: "8.4 orders" },
    { label: "Forces still moved by", text: "9.00e-6" },
    { label: "Cells", text: "30,321" },
    { label: "Turbulence model", text: "SST" },
    { label: "SU2 version", text: "8.5.0" },
    { label: "Mesh quality", text: "0.812" },
  ]);
  expect(solverFacts({ info: {}, reynolds: null })).toEqual([]);
});
