/** The sixteen shots: a low lap and a high lap of eight, one for each stud of a 2 by 8 brick. */

export const PER_LAP = 8;
export const SHOTS = 16;
export const STEP = (2 * Math.PI) / PER_LAP;

export interface Lap { name: string; tilt: number; low: number; high: number; advice: string }

const deg = Math.PI / 180;
export const LAPS: Lap[] = [
  { name: "Low lap", tilt: 10 * deg, low: 0 * deg, high: 21 * deg, advice: "Hold the phone level with the object." },
  { name: "High lap", tilt: 40 * deg, low: 30 * deg, high: 55 * deg, advice: "Raise the phone and look down at the object." },
];

export const lapOf = (position: number) => Math.min(1, Math.floor(position / PER_LAP));
export const angleOf = (position: number) => (position % PER_LAP) * STEP;

/** What to do about the phone's height, or null if it is right. */
export function heightAdvice(tilt: number, lap: Lap): string | null {
  if (tilt < lap.low - 0.02) return "Raise the phone";
  if (tilt > lap.high + 0.02) return "Lower the phone";
  return null;
}
