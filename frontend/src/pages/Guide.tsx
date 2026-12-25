import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { api, type ModelFile } from "../api";
import { useAwake, useLive } from "../hooks";
import { Link } from "../router";
import { pieceImage } from "../three/pieces";
import { count, Notice, Top, useTitle } from "../ui";

const Stage = lazy(() => import("../three/Stage"));

/** Works for your own model and for one someone shared. */
export default function Guide({ id, slug }: { id?: string; slug?: string }) {
  const back = id ? `/b/${id}` : `/m/${slug}`;
  const { value, error } = useLive(async () => {
    if (slug) {
      const s = await api.shared(slug);
      return { title: s.title, model: s.model.id, file: await api.modelFile(s.model.id) };
    }
    const build = await api.build(id!);
    const wanted = new URLSearchParams(location.search).get("model");
    const model = build.models.find((m) => m.id === wanted) ?? build.models.filter((m) => m.state === "ready").at(-1);
    if (!model) throw new Error("This model isn't ready yet.");
    return { title: build.title, model: model.id, file: await api.modelFile(model.id) };
  }, [id, slug]);
  useTitle(value?.title ? `Build ${value.title}` : "Build");
  if (error) return <><Top /><main className="page narrow stack"><Notice bad><p>{error.message}</p></Notice><Link to={back}>Back to the model</Link></main></>;
  return <Steps file={value?.file ?? null} model={value?.model ?? ""} back={back} />;
}

function Steps({ file, model, back }: { file: ModelFile | null; model: string; back: string }) {
  useAwake(true);
  const place = `step-${model}`;
  const [step, setStep] = useState(0);
  const last = file ? file.steps - 1 : 0;

  // Come back to where you left off.
  useEffect(() => {
    if (!file) return;
    const saved = Number(localStorage.getItem(place));
    if (saved > 0 && saved <= file.steps) setStep(saved);
  }, [file, place]);
  useEffect(() => { if (file) localStorage.setItem(place, String(step)); }, [file, place, step]);

  const move = (by: number) => setStep((s) => Math.max(0, Math.min(last + 1, s + by)));
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      if (e.key === "ArrowRight" || e.key === " ") { e.preventDefault(); move(1); }
      if (e.key === "ArrowLeft") move(-1);
    };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  });

  const done = !!file && step > last;
  const { lots, under } = useMemo(() => {
    const lots = new Map<string, { n: number; piece: number; colour: number }>();
    let under = 0;
    if (file && !done)
      for (let o = 0; o < file.bricks.length; o += 10) {
        if (file.bricks[o + 8] !== step) continue;
        const key = `${file.bricks[o + 7]}-${file.bricks[o + 6]}`;
        const lot = lots.get(key) ?? { n: 0, piece: file.bricks[o + 7], colour: file.bricks[o + 6] };
        lot.n++;
        lots.set(key, lot);
        under += file.bricks[o + 9];
      }
    return { lots: [...lots.values()].sort((a, b) => b.piece - a.piece), under };
  }, [file, step, done]);

  return (
    <main className="guide">
      <div className="bar">
        <Link to={back}>Close</Link>
        <span className="soft">{file && (done ? "Finished" : `Step ${step + 1} of ${file.steps}`)}</span>
      </div>
      <div className="need">
        {done ? (
          <div className="stack" style={{ gap: "0.4rem" }}>
            <h1>Done!</h1>
            <p>All {count(file!.bricks.length / 10, "piece")} in place.</p>
          </div>
        ) : (
          <>
            <span className="count" aria-hidden="true">{step + 1}</span>
            <div className="lots callout" aria-live="polite" aria-label={`Pieces for step ${step + 1}`}>
              {lots.map(({ n, piece, colour }) => {
                const p = file!.pieces[piece], c = file!.colours[colour];
                return (
                  <div className="lot" key={`${piece}-${colour}`}>
                    <img src={pieceImage(p.kind, p.size, c.hex)} alt={`${p.kind === "brick" ? "Brick" : "Plate"} ${p.size.replace("x", " by ")}, ${c.name}`} title={`${p.size.replace("x", " × ")} ${c.name}`} />
                    {n}×
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>
      <div className="view">
        <Suspense fallback={null}><Stage model={file} step={done || !file ? null : step} label={done ? "The finished model" : `The model after step ${step + 1}. New pieces are outlined in red.`} /></Suspense>
        {under > 0 && <p className="hint">Clip {under === 1 ? "one piece" : `${under} pieces`} to the underside first, then press this step on.</p>}
      </div>
      <div className="nav">
        <div className="steps">
          <button className="button plain" disabled={step === 0} onClick={() => move(-1)}>Back</button>
          {done ? <Link className="button" to={back}>Close the booklet</Link> : <button className="button" disabled={!file} onClick={() => move(1)}>{step === last ? "Finish" : "Next step"}</button>}
        </div>
        <div className="scrub"><input type="range" aria-label="Go to step" min={0} max={last + 1} value={step} onChange={(e) => setStep(Number(e.target.value))} /></div>
      </div>
    </main>
  );
}
