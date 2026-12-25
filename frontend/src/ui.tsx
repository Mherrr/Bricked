/** Small pieces used on several pages. */

import { type ReactNode, useEffect, useState } from "react";
import { Link } from "./router";
import { SHOTS } from "./capture/plan";

export function Top({ children }: { children?: ReactNode }) {
  return (
    <header className="top">
      <Link to="/" className="wordmark" aria-label="Bricked, front page">Bricked</Link>
      <nav>{children ?? <><Link to="/mine">My models</Link><Link to="/account">Account</Link></>}</nav>
    </header>
  );
}

export function Notice({ bad, children }: { bad?: boolean; children: ReactNode }) {
  return <div className={bad ? "notice bad" : "notice"} role={bad ? "alert" : "status"}>{children}</div>;
}

export type StudState = "empty" | "next" | "taken" | "trouble";

/** Sixteen photos, one for each stud of a 2 by 8 brick. */
export function Studs({ states, onPick }: { states: StudState[]; onPick?: (position: number) => void }) {
  const taken = states.filter((s) => s === "taken" || s === "trouble").length;
  const word = { empty: "not taken yet", next: "next", taken: "taken", trouble: "needs another try" };
  return (
    <div className="studs" role="group" aria-label={`${taken} of ${SHOTS} photos taken`}>
      {states.map((s, i) =>
        onPick ? (
          <button key={i} type="button" className={`stud ${s}`} onClick={() => onPick(i)} aria-label={`Photo ${i + 1}: ${word[s]}`} />
        ) : (
          <span key={i} className={`stud ${s}`} />
        ),
      )}
    </div>
  );
}

/** Asks twice before doing something that can't be undone. */
export function Twice({ label, sure, onYes }: { label: string; sure: string; onYes: () => void }) {
  const [asked, setAsked] = useState(false);
  useEffect(() => {
    if (!asked) return;
    const t = setTimeout(() => setAsked(false), 5000);
    return () => clearTimeout(t);
  }, [asked]);
  return (
    <button type="button" className="textbutton danger" onClick={() => (asked ? onYes() : setAsked(true))}>
      {asked ? sure : label}
    </button>
  );
}

export const cm = (mm: number) => `${Math.round(mm / 10)} cm`;
export const count = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;

export function useTitle(title: string) {
  useEffect(() => {
    document.title = title ? `${title} · Bricked` : "Bricked";
  }, [title]);
}
