import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "./api";

export const messageOf = (e: unknown) => (e instanceof Error ? e.message : "That didn't work. Try again.");

/** Load something, and keep reloading it for as long as `again` returns a delay in milliseconds. */
export function useLive<T>(load: () => Promise<T>, deps: unknown[], again: (value: T) => number | null = () => null) {
  const [value, setValue] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [round, setRound] = useState(0);
  const latest = useRef({ load, again });
  latest.current = { load, again };

  useEffect(() => {
    let timer = 0, live = true, failures = 0;
    const run = async () => {
      let wait: number | null;
      try {
        const next = await latest.current.load();
        if (!live) return;
        failures = 0;
        setValue(next);
        setError(null);
        wait = latest.current.again(next);
      } catch (e) {
        if (!live) return;
        failures++;
        // A dropped connection mid-build shouldn't throw away what's on screen.
        const passing = e instanceof ApiError && (e.status === 0 || e.status >= 500) && failures < 20;
        if (!passing) setError(e as Error);
        wait = passing ? Math.min(1000 * failures, 5000) : null;
      }
      if (wait !== null && live) timer = window.setTimeout(run, wait);
    };
    void run();
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, round]);

  const reload = useCallback(() => setRound((n) => n + 1), []);
  return { value, setValue, error, reload };
}

/** Run an action once at a time, keeping its error message for display. */
export function useAction() {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const run = useCallback(async (work: () => Promise<unknown>) => {
    setBusy(true);
    setProblem(null);
    try {
      await work();
    } catch (e) {
      setProblem(messageOf(e));
    } finally {
      setBusy(false);
    }
  }, []);
  return { busy, problem, run, setProblem };
}

/** Keep the screen on while someone has bricks in both hands. */
export function useAwake(on: boolean) {
  useEffect(() => {
    if (!on || !("wakeLock" in navigator)) return;
    let lock: WakeLockSentinel | null = null;
    const ask = () => {
      if (document.visibilityState === "visible") navigator.wakeLock.request("screen").then((l) => (lock = l), () => {});
    };
    ask();
    document.addEventListener("visibilitychange", ask);
    return () => {
      document.removeEventListener("visibilitychange", ask);
      void lock?.release();
    };
  }, [on]);
}
