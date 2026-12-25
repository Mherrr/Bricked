/** A router small enough to read: the address is the state, and links are ordinary links. */

import { type AnchorHTMLAttributes, useSyncExternalStore } from "react";

const listeners = new Set<() => void>();
const changed = () => listeners.forEach((f) => f());
addEventListener("popstate", changed);

export function go(path: string, how: "push" | "replace" = "push") {
  if (path === location.pathname + location.search) return;
  history[how === "push" ? "pushState" : "replaceState"](null, "", path);
  scrollTo(0, 0);
  changed();
}

export function usePath(): string {
  return useSyncExternalStore((f) => (listeners.add(f), () => listeners.delete(f)), () => location.pathname);
}

export function Link({ to, ...rest }: { to: string } & AnchorHTMLAttributes<HTMLAnchorElement>) {
  return (
    <a
      href={to}
      {...rest}
      onClick={(e) => {
        rest.onClick?.(e);
        // Leave new tabs, windows and downloads to the browser.
        if (e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        go(to);
      }}
    />
  );
}

/** Matches "/b/:id/build" style patterns; returns the named parts, or null. */
export function match(pattern: string, path: string): Record<string, string> | null {
  const parts = (s: string) => s.split("/").filter(Boolean);
  const want = parts(pattern), have = parts(path);
  if (want.length !== have.length) return null;
  const found: Record<string, string> = {};
  for (const [i, w] of want.entries()) {
    if (w.startsWith(":")) found[w.slice(1)] = decodeURIComponent(have[i]);
    else if (w !== have[i]) return null;
  }
  return found;
}
