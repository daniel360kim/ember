import { expect, test } from "vitest";
import { toCsv, toTable } from "./export";

test("the table names units, and gaps are empty cells", () => {
  const table = toTable("Time (s)", [0, 0.5, 1], [
    { id: "tilt", label: "Tilt", unit: { unit: "rad", display_unit: "deg", display_scale: 100 }, y: [1, NaN, 3], band: { low: [0, 1, 2], high: [2, 3, 4], label: "5 to 95 %" } },
    { id: "thrust", label: 'Thrust, "main"', unit: { unit: "N" }, y: [5, 6, 7] },
  ]);
  expect(table.headers).toEqual(["Time (s)", "Tilt (°)", "Tilt, low (°)", "Tilt, high (°)", 'Thrust, "main" (N)']);
  expect(toCsv(table)).toBe('Time (s),Tilt (°),"Tilt, low (°)","Tilt, high (°)","Thrust, ""main"" (N)"\n0,100,0,200,5\n0.5,,100,300,6\n1,300,200,400,7\n');
});

test("the table gives the parts of a stack by themselves", () => {
  const { headers, columns } = toTable("Mach", [0, 1], [{ id: "base", label: "Base", y: [1, 2], above: [10, 20] }]);
  expect(headers).toEqual(["Mach", "Base"]);
  expect(Array.from(columns[1]!)).toEqual([1, 2]);
});
