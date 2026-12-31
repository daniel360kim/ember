import { expect, test } from "vitest";
import { Log } from "./log";
import { firstAt, Table } from "./table";

const rows = (t: number[], v = t) => ({ t: Float64Array.from(t), v: Float32Array.from(v) });
const values = (table: Table, name: string) => [...(table.column(name) as Float64Array)];

test("a table grows and keeps what it has", () => {
  const table = new Table(["t", "v"]);
  for (let i = 0; i < 1000; i++) table.append(rows([10 * i, 10 * i + 1, 10 * i + 2]));
  expect(table.length).toBe(3000);
  for (let i = 1000; i < 3000; i++) table.append(rows([10 * i, 10 * i + 1, 10 * i + 2]));
  expect(table.length).toBe(9000);
  expect(table.column("t")![8999]).toBe(29992);
  expect(table.column("v")![3]).toBe(10);
  expect(table.column("nothing")).toBeNull();
  expect(table.row).toEqual({ t: 29992, v: 29992 });
  expect(table.row).toBe(table.row); // the same object, or a hook would render for ever
});

test("the oldest rows go when there are too many", () => {
  const table = new Table(["t", "v"], 100);
  for (let i = 0; i < 250; i++) table.append(rows([i]));
  expect(table.length).toBeLessThanOrEqual(100);
  expect(table.length).toBeGreaterThan(70);
  expect(table.column("t")!.at(-1)).toBe(249);
  expect(table.row!.v).toBe(249);
  expect(values(table, "t")).toEqual(values(table, "v"));
});

test("a gap keeps the time in order and is not the newest row", () => {
  const table = new Table(["t", "v"]);
  table.append(rows([1, 2, NaN], [1, 2, NaN]));
  expect(values(table, "t")).toEqual([1, 2, 2]);
  expect(table.row).toEqual({ t: 2, v: 2 });
  table.append(rows([5, 6]));
  expect(values(table, "v")).toEqual([1, 2, NaN, 5, 6]);
  expect(table.row!.t).toBe(6);
});

test("rows that are here already are left out, gaps among them as well", () => {
  const table = new Table(["t", "v"]);
  table.append(rows([1, NaN, 3], [1, NaN, 3]));
  table.append(rows([1, NaN, 3, 4], [1, NaN, 3, 4]));
  expect(values(table, "t")).toEqual([1, 1, 3, 4]);
  table.append(rows([3, 4]));
  expect(table.length).toBe(4);
});

test("a column that does not arrive is empty rather than old", () => {
  const table = new Table(["t", "v", "w"]);
  table.append(rows([1, 2]));
  expect(values(table, "w")).toEqual([NaN, NaN]);
  table.clear();
  expect(table.length).toBe(0);
  expect(table.row).toBeNull();
});

test("the first row at a time", () => {
  expect([0, 1, 1.5, 3, 9].map((t) => firstAt([1, 2, 3], t))).toEqual([0, 0, 1, 2, 3]);
});

test("a log keeps the last rows and takes them again after a reconnection", () => {
  const log = new Log<{ n: number; text?: string }>(5);
  log.append([1, 2, 3, 4, 5, 6].map((n) => ({ n })));
  expect(log.rows.map((r) => r.n)).toEqual([2, 3, 4, 5, 6]);
  log.append([{ n: 5, text: "again" }, { n: 6 }, { n: 7 }]);
  expect(log.rows.map((r) => r.n)).toEqual([3, 4, 5, 6, 7]);
  expect(log.rows[2]!.text).toBe("again");
  // The server was started again and counts from one.
  log.append([{ n: 1 }]);
  expect(log.rows.map((r) => r.n)).toEqual([1]);
});
