/** What the guide shows at each step. The same rules as `Model.shown` and `Model.added` on the server. */

import type { ModelFile } from "../api";

/** Numbers per piece in `ModelFile.bricks`. */
export const ROW = 10;
export const HIDDEN = 0, BUILT = 1, NEW = 2;

/** A, B, ... Z, AA, AB, ... for section 1, 2, ... */
export function sectionName(k: number): string {
  let name = "";
  for (; k > 0; k = Math.floor((k - 1) / 26)) name = String.fromCharCode(65 + ((k - 1) % 26)) + name;
  return name;
}

/** For the model and each section, whether it is part of `section` once step `last` is done. */
function inside(model: ModelFile, section: number, last: number): boolean[] {
  return [0, ...model.joins.map((_, i) => i + 1)].map((at) => {
    while (at !== section && at > 0 && model.joins[at - 1][1] <= last) at = model.joins[at - 1][0];
    return at === section;
  });
}

/** For every piece: hidden, built earlier, or new in this step. A section is alone on the table until it is joined on. */
export function stateAt(model: ModelFile, step: number): Uint8Array {
  const own = model.step_section[step], b = model.bricks;
  const now = inside(model, own, step), before = inside(model, own, step - 1);
  const state = new Uint8Array(b.length / ROW);
  for (let i = 0; i < state.length; i++) {
    const at = b[i * ROW + 8], section = model.step_section[at];
    if (at <= step && now[section]) state[i] = at < step && before[section] ? BUILT : NEW;
  }
  return state;
}

/** What to know about a step that its picture doesn't say. */
export function noteFor(model: ModelFile, step: number): string {
  const own = model.step_section[step], b = model.bricks;
  let under = 0;
  for (let o = 0; o < b.length; o += ROW) if (b[o + 8] === step) under += b[o + 9];
  const joining = model.joins.flatMap(([, at], i) => (at === step ? [sectionName(i + 1)] : []));
  const out: string[] = [];
  if (own) out.push(model.step_section.indexOf(own) === step ? `Section ${sectionName(own)}: build this on its own.` : `Section ${sectionName(own)}.`);
  if (under) out.push(`First clip ${under} piece${under > 1 ? "s" : ""} to the underside.`);
  if (joining.length)
    out.push(`Press the new piece onto section${joining.length > 1 ? "s" : ""} ${joining.join(" and ")}, then press it all onto ${own ? `section ${sectionName(own)}` : "the model"}.`);
  return out.join(" ");
}
