import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, type Build, type ShotFacts } from "../api";
import { mod, turnBetween, useAim } from "../capture/motion";
import { toJpeg } from "../capture/photos";
import { angleOf, heightAdvice, LAPS, lapOf, PER_LAP, SHOTS, STEP } from "../capture/plan";
import { messageOf, useAwake } from "../hooks";
import { go, Link } from "../router";
import { Studs, type StudState, useTitle } from "../ui";

const REACH = (5 * Math.PI) / 180;                      // how close to a mark counts as being there

export default function Shoot({ id }: { id: string }) {
  useTitle("Camera");
  useAwake(true);
  const again = useMemo(() => {
    const p = new URLSearchParams(location.search).get("again");
    return p === null ? null : Number(p);
  }, []);
  const video = useRef<HTMLVideoElement>(null);
  const [live, setLive] = useState(false);
  const [trouble, setTrouble] = useState<string | null>(null);
  const [build, setBuild] = useState<Build | null>(null);
  const [states, setStates] = useState<StudState[]>(Array(SHOTS).fill("empty"));
  const [aimed, setAimed] = useState<number | null>(again);
  const [ghost, setGhost] = useState<string | null>(null);
  const [flash, setFlash] = useState(0);
  const [note, setNote] = useState<string | null>(null);
  const sending = useRef(new Set<number>());
  const base = useRef<number | null>(null);
  const [facing, setFacing] = useState(0);              // where the person stands, relative to the first photo
  const motion = sessionStorage.getItem(`motion-${id}`) !== "0";
  const { aim, ref: aimNow, steady } = useAim(motion);

  const walking = build ? !build.turntable : false;
  const guided = walking && aim !== null;               // the phone knows where it is, so it can shoot by itself
  const position = aimed ?? states.findIndex((s) => s === "empty");
  const lapIndex = position < 0 ? 1 : lapOf(position);
  const lap = LAPS[lapIndex];
  const taken = states.filter((s) => s !== "empty").length;

  // ---- camera
  useEffect(() => {
    let stream: MediaStream | null = null, gone = false;
    (async () => {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser can't open the camera here.");
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1440 } },
      });
      if (gone) return stream.getTracks().forEach((t) => t.stop());
      const v = video.current!;
      v.srcObject = stream;
      await v.play();
      setLive(true);
    })().catch((e) => {
      if (gone) return;
      const refused = e instanceof DOMException && e.name === "NotAllowedError";
      setTrouble(refused ? "Bricked needs the camera for this. Allow it in your browser's settings for this page, then reload." : messageOf(e));
    });
    return () => {
      gone = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  // ---- what the server thinks of the photos so far
  const refresh = useCallback(async () => {
    const b = await api.build(id);
    setBuild(b);
    setStates((old) => old.map((s, i) => {
      const p = b.photos.find((q) => q.position === i);
      return p ? (p.problem && p.state !== "waiting" ? "trouble" : "taken") : sending.current.has(i) ? s : "empty";
    }));
    return b;
  }, [id]);
  useEffect(() => {
    let timer = 0, gone = false;
    const look = async () => {
      let wait = 4000;
      try {
        const b = await refresh();
        if (b.photos.some((p) => p.state === "waiting")) wait = 1200;
      } catch (e) {
        if (e instanceof ApiError && e.status && e.status < 500) return setTrouble(e.message);
      }
      if (!gone) timer = window.setTimeout(look, wait);
    };
    void look();
    return () => { gone = true; clearTimeout(timer); };
  }, [refresh, flash]);

  // ---- taking a photo
  const shoot = useCallback(async (at: number) => {
    const v = video.current;
    if (!v || !v.videoWidth || sending.current.has(at)) return;
    sending.current.add(at);
    const now = aimNow.current;
    if (now && base.current === null) base.current = now.heading - angleOf(at);
    const facts: ShotFacts = { position: at, ring: lapOf(at) };
    if (now) Object.assign(facts, { tilt: now.tilt, roll: now.roll });
    if (now && walking) facts.heading = turnBetween(base.current!, now.heading);
    else facts.angle = angleOf(at);
    setFlash((n) => n + 1);
    navigator.vibrate?.(35);
    setStates((s) => s.map((x, i) => (i === at ? "taken" : x)));
    setAimed(null);
    setNote(null);
    try {
      const photo = await toJpeg(v, v.videoWidth, v.videoHeight);
      setGhost((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(photo); });
      for (let attempt = 1; ; attempt++) {
        try {
          await api.addPhoto(id, photo, facts);
          break;
        } catch (e) {
          const passing = e instanceof ApiError && (e.status === 0 || e.status >= 500);
          if (!passing || attempt >= 5) throw e;
          setNote("Waiting for a connection");
          await new Promise((r) => setTimeout(r, 800 * attempt));
        }
      }
      setNote(null);
      if (again !== null) go(`/photos/${id}`, "replace");
    } catch (e) {
      setStates((s) => s.map((x, i) => (i === at ? "empty" : x)));
      setNote(messageOf(e));
    } finally {
      sending.current.delete(at);
    }
  }, [again, aimNow, id, walking]);

  // ---- all sixteen taken
  useEffect(() => {
    if (again !== null || states.some((s) => s === "empty")) return;
    const t = setInterval(() => sending.current.size === 0 && go(`/photos/${id}`, "replace"), 250);
    return () => clearInterval(t);
  }, [states, again, id]);

  // ---- walking round: shoot at each mark
  useEffect(() => {
    if (!guided || !live) return;
    const t = setInterval(() => {
      const now = aimNow.current;
      if (!now || base.current === null) return;
      const from = turnBetween(base.current, now.heading);
      setFacing(from);
      const mark = Math.round(mod(from, 2 * Math.PI) / STEP) % PER_LAP;
      const off = Math.abs(turnBetween(mark * STEP, from));
      const at = lapIndex * PER_LAP + mark;
      if (states[at] === "empty" && off < REACH && !heightAdvice(now.tilt, lap) && steady()) void shoot(at);
    }, 90);
    return () => clearInterval(t);
  }, [guided, live, lapIndex, lap, states, shoot, aimNow, steady]);

  const height = aim && heightAdvice(aim.tilt, lap);
  const say = (() => {
    if (note) return note;
    if (position < 0) return "That's all sixteen. One moment.";
    if (aimed !== null) return `Take photo ${aimed + 1} again${walking ? ", from the same side" : ". Turn the object back to where it was"}.`;
    if (height && taken % PER_LAP === 0) return `${height}. ${lap.advice}`;
    if (taken === 0) return walking ? "Stand in front of it, fit all of it in, and press the red button." : "Fit the whole object in the frame, then press the red button.";
    if (height) return height;
    if (guided) return "Walk round it. Photos take themselves at each mark.";
    if (position === PER_LAP) return `Now the high lap. ${LAPS[1].advice}`;
    return walking ? "Take a step round it, then shoot." : "Turn it an eighth of a turn clockwise, then shoot.";
  })();

  if (trouble) {
    return (
      <main className="page narrow stack" style={{ paddingTop: "3rem" }}>
        <h1>The camera isn't available</h1>
        <p>{trouble}</p>
        <Link to="/new" className="button">Use photos instead</Link>
      </main>
    );
  }

  const shown = states.map((s, i) => (i === position && s !== "taken" ? "next" : s));
  return (
    <main className="shoot">
      <video ref={video} playsInline muted autoPlay />
      {!walking && ghost && aimed === null && <img className="ghost" src={ghost} alt="" key={ghost} />}
      {taken === 0 && <div className="frame" />}
      <div key={flash} className={flash ? "flash on" : "flash"} />

      <header>
        <Link to="/" className="textbutton" style={{ display: "grid", alignItems: "center" }}>Quit</Link>
        <strong>{lap.name}</strong>
        <span>{Math.min(taken + 1, SHOTS)} of {SHOTS}</span>
      </header>

      {guided && base.current !== null ? <Dial facing={facing} states={states.slice(lapIndex * PER_LAP, (lapIndex + 1) * PER_LAP)} /> : <div />}
      {aim && <Level tilt={aim.tilt} low={lap.low} high={lap.high} />}

      <footer>
        <p className="say" aria-live="polite">{say}</p>
        <Studs states={shown} onPick={(i) => states[i] !== "empty" && setAimed(i === aimed ? null : i)} />
        <div className="shutter-row">
          <span />
          <button className="shutter" disabled={!live || position < 0} onClick={() => shoot(position)} aria-label="Take photo" />
          {taken >= PER_LAP && taken < SHOTS
            ? <button className="textbutton" onClick={() => go(`/photos/${id}`, "replace")}>Stop here</button>
            : <span />}
        </div>
      </footer>
    </main>
  );
}

/** Seen from above: the marks round the object, and where the person is standing. */
function Dial({ facing, states }: { facing: number; states: StudState[] }) {
  const at = (a: number, r: number) => [50 + Math.sin(a) * r, 50 + Math.cos(a) * r] as const;
  return (
    <svg className="dial" viewBox="0 0 100 100" aria-hidden="true">
      <circle cx="50" cy="50" r="40" fill="none" stroke="#fff" strokeWidth="1.5" strokeDasharray="1 3.2" />
      {states.map((s, i) => {
        const [x, y] = at(i * STEP, 40);
        return <circle key={i} cx={x} cy={y} r="5" fill={s === "empty" ? "none" : s === "trouble" ? "var(--red)" : "#fff"} stroke="#fff" strokeWidth="2" />;
      })}
      {(() => {
        const [x, y] = at(facing, 27);
        return <path d="M0 6.5 6 -4.5H-6Z" fill="#fff" transform={`translate(${x} ${y}) rotate(${(-facing * 180) / Math.PI})`} />;
      })()}
    </svg>
  );
}

/** How far the phone is tilted, and how far it should be. */
function Level({ tilt, low, high }: { tilt: number; low: number; high: number }) {
  const top = 75 * (Math.PI / 180), bottom = -12 * (Math.PI / 180);
  const at = (v: number) => `${100 - Math.min(1, Math.max(0, (v - bottom) / (top - bottom))) * 100}%`;
  return (
    <div className={tilt >= low - 0.02 && tilt <= high + 0.02 ? "level good" : "level"} aria-hidden="true">
      <div className="zone" style={{ top: at(high), bottom: `calc(100% - ${at(low)})` }} />
      <div className="mark" style={{ top: at(tilt) }} />
    </div>
  );
}
