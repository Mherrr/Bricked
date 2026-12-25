import { useRef } from "react";
import { api, type Photo } from "../api";
import { lapOf, PER_LAP, SHOTS } from "../capture/plan";
import { inOrder, prepare } from "../capture/photos";
import { useAction, useLive } from "../hooks";
import { go, Link } from "../router";
import { Notice, Top, useTitle } from "../ui";

export default function Review({ id }: { id: string }) {
  useTitle("Check your photos");
  const { value: build, error, reload } = useLive(() => api.build(id), [id], (b) => (b.photos.some((p) => p.state === "waiting") ? 900 : null));
  const { busy, problem, run } = useAction();
  const picker = useRef<HTMLInputElement>(null);
  const replacing = useRef(0);

  if (error) return <><Top /><main className="page narrow stack"><Notice bad><p>{error.message}</p></Notice><Link to="/new">Start a new model</Link></main></>;
  if (!build) return <Top />;

  const photos = build.photos;
  const waiting = photos.filter((p) => p.state === "waiting").length;
  const troubled = photos.filter((p) => p.problem);
  const usable = photos.length - troubled.length;
  const camera = photos.some((p) => p.ring !== null);
  const laps = photos.length === SHOTS ? [0, 1].map((r) => photos.filter((p) => lapOf(p.position) === r)) : [photos];

  const retake = (p: Photo) => {
    if (camera) return go(`/shoot/${id}?again=${p.position}`);
    replacing.current = p.position;
    picker.current?.click();
  };
  const replace = (file: File | undefined) =>
    file && run(async () => {
      const { photo, exif } = await prepare(inOrder([file])[0]);
      await api.addPhoto(id, photo, { position: replacing.current }, exif);
      reload();
    });

  return (
    <>
      <Top />
      <main className="page stack">
        <h1 style={{ fontSize: "clamp(2.1rem, 8vw, 3rem)" }}>{waiting ? `Finding the object, ${photos.length - waiting} of ${photos.length}` : troubled.length ? "Some photos need another try" : "These look good"}</h1>
        <p>The object should be in colour and everything else faded. Tap a photo to replace it.</p>
        {(problem || build.error) && <Notice bad><p>{problem ?? build.error}</p></Notice>}
        {laps.map((lap, r) => (
          <section key={r} className="stack" style={{ gap: "0.5rem" }}>
            {laps.length > 1 && <h3>{r === 0 ? "Low lap" : "High lap"}</h3>}
            <ul className="thumbs">
              {lap.map((p) => (
                <li key={p.id}>
                  <button className={`thumb ${p.problem ? "trouble" : ""} ${p.state === "waiting" ? "pending" : ""}`} onClick={() => retake(p)} aria-label={`Photo ${p.position + 1}. ${p.problem ?? (p.state === "waiting" ? "Still looking" : "Looks fine")} Replace it.`}>
                    <img src={p.preview} alt="" />
                    <span className="tag">{laps.length > 1 ? (p.position % PER_LAP) + 1 : p.position + 1}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ))}
        {troubled.length > 0 && (
          <Notice>
            {[...new Map(troubled.map((p) => [p.problem, troubled.filter((q) => q.problem === p.problem).map((q) => q.position + 1)]))].map(([why, which]) => (
              <p key={why}><strong>{which.length > 1 ? "Photos" : "Photo"} {which.join(", ")}:</strong> {why}</p>
            ))}
          </Notice>
        )}
        <div className="row">
          <button className="button" aria-busy={busy} disabled={busy || waiting > 0 || usable < 4} onClick={() => run(async () => {
            await api.start(id, { size: 20, style: "bricks", stand: "auto" });
            go(`/b/${id}`);
          })}>
            {troubled.length && usable >= 4 ? "Make it anyway" : "Make my model"}
          </button>
          {camera && photos.length < SHOTS && <Link to={`/shoot/${id}`}>Take the other {SHOTS - photos.length}</Link>}
        </div>
        <input ref={picker} type="file" accept="image/*,.heic,.heif" hidden onChange={(e) => { void replace(e.target.files?.[0]); e.target.value = ""; }} />
      </main>
    </>
  );
}
