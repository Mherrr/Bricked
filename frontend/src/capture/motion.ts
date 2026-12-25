/** Which way the phone is pointing, from its motion sensors. All angles in radians. */

import { useCallback, useEffect, useRef, useState } from "react";

export interface Aim {
  /** How far the back camera points below the horizon. */
  tilt: number;
  /** How far the picture is turned from level. */
  roll: number;
  /** Which side of the object the phone is on, if it points at the object. Only differences mean anything. */
  heading: number;
}

const rad = Math.PI / 180;

/** Angles as the browser reports them (degrees, W3C order Z-X'-Y'') to where the back camera points. */
export function aimOf(alpha: number, beta: number, gamma: number): Aim {
  const [a, b, g] = [alpha * rad, beta * rad, gamma * rad];
  const [ca, sa, cb, sb, cg, sg] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b), Math.cos(g), Math.sin(g)];
  // The back camera looks along the phone's -Z axis. In east, north, up:
  const east = -(ca * sg + sa * sb * cg);
  const north = -(sa * sg - ca * sb * cg);
  const up = -(cb * cg);
  // Gravity in the phone's own axes (X right, Y towards the top edge).
  const gx = cb * sg, gy = -sb;
  const roll = Math.atan2(-gx, -gy);
  return {
    tilt: Math.asin(Math.max(-1, Math.min(1, -up))),
    // Photos are upright however the phone is held, so quarter turns don't count.
    roll: mod(roll + Math.PI / 4, Math.PI / 2) - Math.PI / 4,
    heading: Math.atan2(-east, north),
  };
}

export const mod = (v: number, m: number) => ((v % m) + m) % m;

/** Signed difference between two directions, from -180 to 180 degrees. */
export const turnBetween = (from: number, to: number) => mod(to - from + Math.PI, 2 * Math.PI) - Math.PI;

type AskFirst = typeof DeviceOrientationEvent & { requestPermission?: () => Promise<"granted" | "denied"> };

/** iPhones only answer this from inside a tap. */
export async function allowMotion(): Promise<boolean> {
  if (!("DeviceOrientationEvent" in window)) return false;
  const ask = (DeviceOrientationEvent as AskFirst).requestPermission;
  if (!ask) return true;
  try {
    return (await ask.call(DeviceOrientationEvent)) === "granted";
  } catch {
    return false;
  }
}

/** Live aim: `ref` always has the latest reading, `aim` updates a few times a second for display. */
export function useAim(on: boolean) {
  const ref = useRef<Aim | null>(null);
  const speed = useRef({ at: 0, value: 1 });           // how fast the phone is turning, in radians a second
  const [aim, setAim] = useState<Aim | null>(null);
  useEffect(() => {
    if (!on) return;
    const heard = (e: DeviceOrientationEvent) => {
      if (e.alpha === null || e.beta === null || e.gamma === null) return;
      const next = aimOf(e.alpha, e.beta, e.gamma);
      const last = ref.current, now = performance.now(), gap = Math.max(1, now - speed.current.at) / 1000;
      if (last) {
        // Averaged over about 0.15 s, however often this phone reports.
        const moved = Math.hypot(next.tilt - last.tilt, turnBetween(last.heading, next.heading) * Math.cos(next.tilt)) / gap;
        const keep = Math.exp(-gap / 0.15);
        speed.current.value = keep * speed.current.value + (1 - keep) * moved;
      }
      speed.current.at = now;
      ref.current = next;
    };
    addEventListener("deviceorientation", heard);
    const timer = setInterval(() => setAim(ref.current), 80);
    return () => {
      removeEventListener("deviceorientation", heard);
      clearInterval(timer);
      ref.current = null;
    };
  }, [on]);
  /** True when the phone is steady enough for a sharp photo. */
  const steady = useCallback(() => speed.current.value < 0.2, []);   // stable: effects depend on it
  return { aim, ref, steady };
}
