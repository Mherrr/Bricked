import { describe, expect, it } from "vitest";
import type { ModelFile } from "../api";
import { noteFor, sectionName, stateAt } from "./steps";

/** One row per piece: only the step and "clipped on from below" matter here. */
const piece = (step: number, under = 0) => [0, 0, 0, 1, 1, 3, 0, 0, step, under];

/** Step 0 starts the model; 1 and 2 build section A; 3 builds B, which goes into A in step 4; A goes on in step 5. */
const gate = {
  steps: 7,
  step_section: [0, 1, 1, 2, 1, 0, 0],
  joins: [[0, 5], [1, 4]],
  bricks: [piece(0), piece(1), piece(2, 1), piece(3), piece(4), piece(5), piece(6)].flat(),
} as unknown as ModelFile;

describe("stateAt", () => {
  it("shows a section on its own until it is joined on", () => {
    expect([...stateAt(gate, 0)]).toEqual([2, 0, 0, 0, 0, 0, 0]);
    expect([...stateAt(gate, 2)]).toEqual([0, 1, 2, 0, 0, 0, 0]);
    expect([...stateAt(gate, 3)]).toEqual([0, 0, 0, 2, 0, 0, 0]);
    expect([...stateAt(gate, 4)]).toEqual([0, 1, 1, 2, 2, 0, 0]);
  });
  it("counts a section as new when it goes on", () => {
    expect([...stateAt(gate, 5)]).toEqual([1, 2, 2, 2, 2, 2, 0]);
    expect([...stateAt(gate, 6)]).toEqual([1, 1, 1, 1, 1, 1, 2]);
  });
});

it("says what the picture doesn't", () => {
  expect(noteFor(gate, 0)).toBe("");
  expect(noteFor(gate, 1)).toBe("Section A: build this on its own.");
  expect(noteFor(gate, 2)).toBe("Section A. First clip 1 piece to the underside.");
  expect(noteFor(gate, 4)).toBe("Section A. Press the new piece onto section B, then press it all onto section A.");
  expect(noteFor(gate, 5)).toBe("Press the new piece onto section A, then press it all onto the model.");
});

it("names sections like spreadsheet columns", () => {
  expect([1, 2, 26, 27, 52, 53, 703].map(sectionName)).toEqual(["A", "B", "Z", "AA", "AZ", "BA", "AAA"]);
});
