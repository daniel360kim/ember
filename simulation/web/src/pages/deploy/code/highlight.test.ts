import { expect, test } from "vitest";
import { foldsOf, tokensOf, type TokenKind } from "./highlight";

const kinds = (line: string) => tokensOf(line).filter((t) => t.kind !== "plain").map(({ kind, text }): [TokenKind, string] => [kind, text]);

test("every kind of thing in the exported code is told apart", () => {
  expect(kinds('#include "control/policy_controller.h"')).toEqual([["directive", "#include"], ["string", '"control/policy_controller.h"']]);
  expect(kinds("#include <cmath>")).toEqual([["directive", "#include"], ["string", "<cmath>"]]);
  expect(kinds("constexpr float kFullAngle = 0.08726646f;  // rad, for an action of 1")).toEqual([
    ["keyword", "constexpr"], ["type", "float"], ["constant", "kFullAngle"], ["number", "0.08726646f"], ["comment", "// rad, for an action of 1"],
  ]);
  expect(kinds("GimbalCmd PolicyController::Update(const CtrlInput& in, float dt) {")).toEqual([["type", "GimbalCmd"], ["type", "PolicyController"], ["keyword", "const"], ["type", "CtrlInput"], ["type", "float"]]);
  expect(kinds("  if (i < 1e-6f && hidden_layer1_ > 3)")).toEqual([["keyword", "if"], ["number", "1e-6f"], ["number", "3"]]);
});

test("nothing of a line is lost", () => {
  for (const line of ["", "    {0.1f, -2.5e-05f,", "  m.command.x_deg = std::clamp(-kDegPerRad * nozzle[0], -kGimbalLimitDeg, kGimbalLimitDeg);", "template <int kOut, int kIn>", "// Pure C++17 — no Arduino.h"]) {
    expect(tokensOf(line).map((t) => t.text).join("")).toBe(line);
  }
});

test("long tables of numbers can be put away, short ones and code cannot", () => {
  const rows = (n: number) => Array.from({ length: n }, () => "    0.1f, 0.2f,");
  const lines = ["constexpr float kScale = 2.0f;", "constexpr float kLayer1Weight[64][7] = {", ...rows(20), "};", "constexpr float kBias[2] = {", ...rows(1), "};", "void Run() {", ...rows(20), "}"];
  expect(foldsOf(lines)).toEqual([{ first: 1, last: 22, count: 448 }]);
  expect(foldsOf(["constexpr float kCut[9] = {", ...rows(9)])).toEqual([]);
});
