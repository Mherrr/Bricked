import { useRef, useState } from "react";
import { api } from "../api";
import { allowMotion } from "../capture/motion";
import { inOrder, pool, prepare } from "../capture/photos";
import { useAction } from "../hooks";
import { go } from "../router";
import { Notice, Top, useTitle } from "../ui";

const MOST = 48;

export default function Start() {
  useTitle("New model");
  const { busy, problem, run, setProblem } = useAction();
  const [sent, setSent] = useState<[number, number] | null>(null);
  const photos = useRef<HTMLInputElement>(null);
  const scan = useRef<HTMLInputElement>(null);

  const shoot = (turntable: boolean) =>
    run(async () => {
      const motion = await allowMotion();               // has to happen inside the tap
      const build = await api.newBuild(turntable);
      sessionStorage.setItem(`motion-${build.id}`, motion ? "1" : "0");
      go(`/shoot/${build.id}`);
    });

  const upload = (list: FileList | null) => {
    const files = inOrder([...(list ?? [])]);
    if (files.length < 6) return setProblem("Pick at least 6 photos that go all the way round. Sixteen works best.");
    if (files.length > MOST) return setProblem(`Pick ${MOST} photos or fewer.`);
    void run(async () => {
      const build = await api.newBuild(true);
      let done = 0;
      setSent([0, files.length]);
      await pool(files, 3, async (file, position) => {
        const { photo, exif } = await prepare(file);
        await api.addPhoto(build.id, photo, { position }, exif);
        setSent([++done, files.length]);
      });
      go(`/photos/${build.id}`);
    }).finally(() => setSent(null));
  };

  const uploadScan = (file: File | undefined) =>
    file && run(async () => {
      const build = await api.newBuild(true);
      await api.addScan(build.id, file);
      await api.start(build.id, { size: 20, style: "bricks", stand: "auto" });
      go(`/b/${build.id}`);
    });

  return (
    <>
      <Top />
      <main className="page narrow stack">
        <h1 style={{ fontSize: "clamp(2.1rem, 8vw, 3rem)" }}>How will you photograph it?</h1>
        {problem && <Notice bad><p>{problem}</p></Notice>}
        {sent ? (
          <div className="making" aria-live="polite">
            <h2>Sending photo {Math.min(sent[0] + 1, sent[1])} of {sent[1]}</h2>
            <progress value={sent[0]} max={sent[1]} style={{ width: "100%" }} />
          </div>
        ) : (
          <>
            <ul className="ways">
              <li>
                <button className="way" disabled={busy} onClick={() => shoot(true)}>
                  <TurnIt />
                  <span><h3>Turn it on a table</h3><span className="soft">For anything you can pick up. Stay where you are and turn the object a little for each photo.</span></span>
                </button>
              </li>
              <li>
                <button className="way" disabled={busy} onClick={() => shoot(false)}>
                  <WalkRound />
                  <span><h3>Walk around it</h3><span className="soft">For chairs, bikes and statues. The camera shoots by itself as you go round.</span></span>
                </button>
              </li>
            </ul>
            <div className="stack" style={{ gap: "0.2rem", paddingTop: "0.6rem" }}>
              <button className="textbutton" style={{ justifySelf: "start" }} disabled={busy} onClick={() => photos.current?.click()}>
                Use photos I already have
              </button>
              <p className="soft">In the order you took them, going once round low and once round high.</p>
            </div>
            <div className="stack" style={{ gap: "0.2rem" }}>
              <button className="textbutton" style={{ justifySelf: "start" }} disabled={busy} onClick={() => scan.current?.click()}>
                Use a 3D scan
              </button>
              <p className="soft">A GLB, OBJ, PLY or STL file, for example from a LiDAR scanning app. Scans show hollows that photos can't.</p>
            </div>
            <input ref={photos} type="file" accept="image/*,.heic,.heif" multiple hidden onChange={(e) => { upload(e.target.files); e.target.value = ""; }} />
            <input ref={scan} type="file" accept=".glb,.obj,.ply,.stl,.zip" hidden onChange={(e) => { void uploadScan(e.target.files?.[0]); e.target.value = ""; }} />
          </>
        )}
      </main>
    </>
  );
}

const ink = { fill: "none", stroke: "currentColor", strokeWidth: 2.5, strokeLinecap: "round", strokeLinejoin: "round" } as const;

function TurnIt() {
  return (
    <svg viewBox="0 0 104 80" aria-hidden="true">
      <g {...ink}>
        <ellipse cx="58" cy="62" rx="34" ry="10" />
        <path d="M47 58V30q0-5 11-5t11 5v28q0 4-11 4t-11-4Z" fill="var(--green)" />
        <path d="M88 48q8 8 0 17m0 0 8-2m-8 2-1-8" stroke="var(--red)" />
        <rect x="5" y="26" width="13" height="25" rx="2.5" fill="var(--sheet)" />
        <path d="M22 38h12" strokeDasharray="1 5" />
      </g>
    </svg>
  );
}

function WalkRound() {
  return (
    <svg viewBox="0 0 104 80" aria-hidden="true">
      <g {...ink}>
        <ellipse cx="52" cy="50" rx="44" ry="22" strokeDasharray="1 6" />
        <path d="M41 26v20h22V26M41 46v13M63 46v13M41 36h22" fill="none" stroke="var(--green)" strokeWidth="4" />
        <rect x="8" y="50" width="12" height="22" rx="2.5" fill="var(--sheet)" />
        <path d="M28 74q12 5 26 4m0 0-6-5m6 5-7 4" stroke="var(--red)" />
      </g>
    </svg>
  );
}
