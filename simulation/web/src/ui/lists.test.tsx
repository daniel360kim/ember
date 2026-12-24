// @vitest-environment jsdom
import { act, useState } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { click, press, render } from "../test/render";
import { DataTable, sortRows, type Column } from "./DataTable";
import { TreeList, type TreeNode } from "./TreeList";

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  Element.prototype.scrollIntoView = () => {};
});

interface Row {
  id: string;
  apogee: number | null;
}
const COLUMNS: Column<Row>[] = [{ id: "id", header: "Name", value: (r) => r.id }, { id: "apogee", header: "Apogee", numeric: true, value: (r) => r.apogee }];
const row = (id: string, apogee: number | null) => ({ id, apogee });

test("sorting is numeric where it should be, and rows without a value come last both ways", () => {
  const rows = [row("f10", 5), row("f2", null), row("f1", 30)];
  const names = (column: number, descending: boolean) => sortRows(rows, COLUMNS[column], descending).map((r) => r.id);
  expect(names(0, false)).toEqual(["f1", "f2", "f10"]);
  expect(names(1, false)).toEqual(["f10", "f1", "f2"]);
  expect(names(1, true)).toEqual(["f1", "f10", "f2"]);
  expect(sortRows(rows, undefined, false)).toBe(rows);
});

test("a table is sorted by its headers, walked with the arrow keys and ticked", async () => {
  const rows = [row("a", 2), row("b", 1), row("c", 3)];
  function Host() {
    const [selected, setSelected] = useState<string | null>("a");
    const [checked, setChecked] = useState(new Set<string>());
    return (
      <>
        <p>{`${selected} ${[...checked].join()}`}</p>
        <DataTable label="Flights" columns={COLUMNS} rows={rows} rowKey={(r) => r.id} selected={selected} onSelect={setSelected} checked={checked} onCheckedChange={setChecked} />
      </>
    );
  }
  const { get, container } = await render(<Host />);
  const order = () => [...container.querySelectorAll("tbody tr")].map((tr) => tr.querySelectorAll("td")[1]!.textContent);
  await click([...container.querySelectorAll("th button")].find((b) => b.textContent === "Apogee")!);
  expect(order()).toEqual(["b", "a", "c"]);
  const scroll = container.querySelector("table")!.parentElement!;
  await act(async () => scroll.focus());
  await press(scroll, "ArrowDown");
  expect(get("p").textContent).toBe("c ");
  await click(container.querySelectorAll('[aria-label="Select row"]')[0]!);
  expect(get("p").textContent).toBe("c b");
  await click(get('[aria-label="Select all"]'));
  expect(get("p").textContent!.split(" ")[1]!.split(",").sort()).toEqual(["a", "b", "c"]);
});

test("long tables draw only the rows in view", async () => {
  const rows = Array.from({ length: 5000 }, (_, i) => row(`r${i}`, i));
  const { container } = await render(<DataTable label="Flights" columns={COLUMNS} rows={rows} rowKey={(r) => r.id} />);
  const drawn = container.querySelectorAll("tbody tr").length;
  expect(drawn).toBeGreaterThan(5);
  expect(drawn).toBeLessThan(60);
  expect(container.querySelector("table")!.getAttribute("aria-rowcount")).toBe("5000");
});

test("a row that is selected elsewhere on the page comes into view", async () => {
  const rows = Array.from({ length: 300 }, (_, i) => row(`f${i}`, i));
  const table = (selected: string) => <DataTable label="Flights" columns={COLUMNS} rows={rows} rowKey={(r) => r.id} selected={selected} onSelect={() => {}} />;
  const { container, rerender } = await render(table("f0"));
  const shown = () => [...container.querySelectorAll("tbody tr[aria-selected]")].map((r) => r.firstChild!.textContent);
  expect(shown()).not.toContain("f250");
  await rerender(table("f250"));
  await act(async () => container.querySelector("table")!.parentElement!.dispatchEvent(new Event("scroll"))); // jsdom does not send it by itself
  expect(shown()).toContain("f250");
  expect(container.querySelector('[aria-selected="true"]')!.textContent).toContain("f250");
});

const NODES: TreeNode[] = [
  { id: "stage", label: "Stage", children: [{ id: "nose", label: "Nose", movable: true }, { id: "tube", label: "Tube", movable: true, children: [{ id: "chute", label: "Chute" }] }] },
];

test("a node is dropped onto another parent only where that accepts it", async () => {
  const moved = vi.fn();
  const nodes: TreeNode[] = [
    { id: "nose", label: "Nose", movable: true, children: [{ id: "altimeter", label: "Altimeter", detachable: true }] },
    { id: "tube", label: "Tube", movable: true, children: [{ id: "chute", label: "Chute", detachable: true }] },
  ];
  const { get } = await render(
    <TreeList label="Parts" nodes={nodes} selected={null} onSelect={() => {}} onMove={() => {}} accepts={(_, onto) => onto === "tube"} onMoveInto={moved} />,
  );
  const drag = (type: string, id: string) => act(async () => {
    const event = new Event(type, { bubbles: true, cancelable: true });
    Object.assign(event, { dataTransfer: {}, clientY: 0 });
    get(`[data-node="${id}"]`).dispatchEvent(event);
  });
  await drag("dragstart", "altimeter");
  await drag("dragover", "chute");
  await drag("drop", "chute");
  expect(moved).not.toHaveBeenCalled();
  await drag("dragover", "tube");
  expect(get('[data-node="tube"]').dataset.drop).toBe("into");
  await drag("drop", "tube");
  expect(moved).toHaveBeenCalledExactlyOnceWith("altimeter", "tube");
});

test("a tree is walked, folded and rearranged with the keyboard", async () => {
  const moves = vi.fn();
  function Host() {
    const [selected, setSelected] = useState("stage");
    return (
      <>
        <p>{selected}</p>
        <TreeList label="Parts" nodes={NODES} selected={selected} onSelect={setSelected} onMove={moves} />
      </>
    );
  }
  const { get, container } = await render(<Host />);
  const tree = get("[role=tree]");
  const labels = () => [...container.querySelectorAll("[role=treeitem]")].map((n) => n.textContent);
  await press(tree, "ArrowRight"); // into the open stage
  expect(get("p").textContent).toBe("nose");
  await press(tree, "ArrowDown");
  await press(tree, "ArrowLeft"); // closes the tube
  expect(labels()).toEqual(["Stage", "Nose", "Tube"]);
  await press(tree, "ArrowRight");
  await press(tree, "End");
  expect(get("p").textContent).toBe("chute");
  await press(tree, "ArrowLeft"); // back to its parent
  expect(get("p").textContent).toBe("tube");
  await press(tree, "ArrowUp", { altKey: true });
  expect(moves).toHaveBeenCalledWith("tube", 0);
  await press(tree, "ArrowDown", { altKey: true });
  expect(moves).toHaveBeenCalledTimes(1); // already last
});

test("a node selected elsewhere comes into view, out of a closed branch if need be", async () => {
  const tree = (selected: string) => <TreeList label="Parts" nodes={NODES} selected={selected} onSelect={() => {}} />;
  const { container, get, rerender } = await render(tree("tube"));
  const rows = () => container.querySelectorAll("[role=treeitem]").length;
  await click(get('[data-node="stage"] button'));
  expect(rows()).toBe(1);
  const seen = vi.spyOn(Element.prototype, "scrollIntoView");
  await rerender(tree("chute"));
  expect(rows()).toBe(4);
  expect(seen).toHaveBeenCalled();
  await click(get('[data-node="tube"] button')); // closing it again is respected
  expect(rows()).toBe(3);
});
