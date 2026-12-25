import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { api, type BrickModel, type Build, type ModelFile, type PartRow, type Wish } from "../api";
import { useAction, useLive } from "../hooks";
import { go, Link } from "../router";
import { pieceImage } from "../three/pieces";
import { cm, count, Notice, Top, Twice, useTitle } from "../ui";

const Stage = lazy(() => import("../three/Stage"));

export default function Result({ id }: { id: string }) {
  const { value: build, setValue, error } = useLive(() => api.build(id), [id], (b) => (b.state === "working" ? 700 : null));
  useTitle(build?.title || "Your model");
  if (error) return <Message title="We couldn't open this model" text={error.message} />;
  if (!build) return <Top />;
  if (build.state === "working") return <Making build={build} />;
  if (build.state === "draft") return <Draft id={id} />;
  if (build.state === "failed") return <Failed build={build} />;
  return <Finished build={build} change={setValue} />;
}

function Message({ title, text }: { title: string; text: string }) {
  return <><Top /><main className="page narrow stack"><h1>{title}</h1><p>{text}</p><Link to="/new" className="button">Start a new model</Link></main></>;
}

function Draft({ id }: { id: string }) {
  useEffect(() => go(`/photos/${id}`, "replace"), [id]);
  return <Top />;
}

function Failed({ build }: { build: Build }) {
  return (
    <>
      <Top />
      <main className="page narrow stack">
        <h1>This one didn't work</h1>
        <Notice bad><p>{build.error}</p></Notice>
        <div className="row">
          {build.source === "photos" && build.photos.length > 0 && <Link to={`/photos/${build.id}`} className="button">Look at the photos</Link>}
          <Link to="/new">Start again</Link>
        </div>
      </main>
    </>
  );
}

const STAGES = ["cutout", "cameras", "shape", "bricks"] as const;
const DOING: Record<string, string> = {
  queued: "Waiting for a turn",
  cutout: "Finding the object in each photo",
  cameras: "Working out where each photo was taken",
  shape: "Carving the shape",
  bricks: "Choosing the bricks",
};

function Making({ build }: { build: Build }) {
  const at = STAGES.indexOf(build.stage as (typeof STAGES)[number]);
  const share = at < 0 ? 0 : (at + build.progress) / STAGES.length;
  const layers = 12;
  return (
    <>
      <Top />
      <main className="making" aria-live="polite">
        <div className="layers" aria-hidden="true">
          {Array.from({ length: layers }, (_, i) => <i key={i} className={layers - i <= Math.ceil(share * layers) ? "done" : ""} />)}
        </div>
        <div className="stack" style={{ gap: "0.4rem", textAlign: "center", justifyItems: "center" }}>
          <h1 style={{ fontSize: "1.8rem" }}>{DOING[build.stage] ?? "Starting"}</h1>
          <p className="soft">{build.ahead > 0 ? `${count(build.ahead, "job")} ahead of yours.` : "This takes about half a minute. You can close the page and find it later under My models."}</p>
        </div>
      </main>
    </>
  );
}

const wishOf = (m: BrickModel): Wish => ({ size: m.size, style: m.style, stand: m.stand });

function Finished({ build, change }: { build: Build; change: (b: Build) => void }) {
  const newest = build.models.filter((m) => m.state === "ready").at(-1) ?? build.models[0];
  const [shown, setShown] = useState<BrickModel>(build.models.find((m) => m.id === build.share?.model) ?? newest);
  const [wish, setWish] = useState<Wish>(wishOf(shown));
  const [file, setFile] = useState<ModelFile | null>(null);
  const [title, setTitle] = useState(build.title);
  const { busy, problem, run, setProblem } = useAction();
  const stale = wish.size !== shown.size || wish.style !== shown.style || wish.stand !== shown.stand;

  useEffect(() => {
    let gone = false;
    api.modelFile(shown.id).then((f) => !gone && setFile(f), (e) => !gone && setProblem(e.message));
    return () => { gone = true; };
  }, [shown.id, setProblem]);

  // Ask for the new version once the slider has rested for a moment.
  useEffect(() => {
    if (!stale) return;
    let gone = false;
    const t = setTimeout(() => void run(async () => {
      let m = await api.wantModel(build.id, wish);
      while (m.state === "waiting" && !gone) {
        await new Promise((r) => setTimeout(r, 350));
        m = await api.modelState(m.id);
      }
      if (gone) return;
      if (m.state === "failed") throw new Error("This size didn't work. Try another one.");
      setShown(m);
    }), 320);
    return () => { gone = true; clearTimeout(t); };
  }, [wish, stale, build.id, run]);

  const rename = () => title.trim() !== build.title && void run(async () => change(await api.change(build.id, { title })));
  const longest = file && Math.max(...file.millimetres);

  return (
    <div className={stale ? "wide busy" : "wide"}>
      <Top />
      <main className="result">
        <Suspense fallback={<div className="stage" />}>
          <Stage model={file} label={`${build.title || "Your object"} in bricks. Drag to turn it.`} />
        </Suspense>
        <div className="panel">
          <input className="title" aria-label="Name" placeholder="Name your model" maxLength={80} value={title} onChange={(e) => setTitle(e.target.value)} onBlur={rename} onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />
          {problem && <Notice bad><p>{problem}</p></Notice>}
          {build.report?.rough && <Notice><p>Some photos didn't agree with each other, so parts of this may look off. Keep the object still on its spot and try again for a cleaner model.</p></Notice>}
          <Facts file={file} />
          <label className="field">
            <span className="row" style={{ justifyContent: "space-between" }}>
              <strong>Size</strong>
              <span>{stale || !longest ? cm(wish.size * 8) : cm(longest)} on its longest side</span>
            </span>
            <input type="range" min={10} max={48} step={1} value={wish.size} onChange={(e) => setWish({ ...wish, size: Number(e.target.value) })} />
          </label>
          <Choice name="style" legend="Pieces" value={wish.style} options={[["bricks", "Bricks"], ["plates", "Bricks and thin plates"]]} onChange={(style) => setWish({ ...wish, style })}
            help={wish.style === "plates" ? "Smoother curves and finer detail, with two to three times the pieces." : "Chunky, quick to build and cheaper."} />
          <Choice name="stand" legend="Stand" value={wish.stand} options={[["auto", "If it needs one"], ["always", "Yes"], ["never", "No"]]} onChange={(stand) => setWish({ ...wish, stand })} />
          <Link to={`/b/${build.id}/build?model=${shown.id}`} className="button wide">Build it step by step</Link>
          <Files model={shown} />
          <Share build={build} model={shown} change={change} />
          <Parts model={shown} />
          <Twice label="Delete this model" sure="Tap again to delete it for good" onYes={() => run(async () => { await api.remove(build.id); go("/mine", "replace"); })} />
          <p className="hidden" aria-live="polite">{busy ? "Rebuilding" : ""}</p>
        </div>
      </main>
    </div>
  );
}

export function Facts({ file }: { file: ModelFile | null }) {
  const [x, y, z] = file?.millimetres ?? [0, 0, 0];
  const pieces = file ? file.bricks.length / 10 : 0;
  return (
    <dl className="facts" style={{ opacity: file ? 1 : 0 }}>
      <div><dt>Pieces</dt><dd>{pieces.toLocaleString("en")}</dd></div>
      <div><dt>Steps</dt><dd>{file?.steps}</dd></div>
      <div><dt>Height</dt><dd>{cm(y)}</dd></div>
      <div><dt>Footprint</dt><dd>{Math.round(x / 10)} × {cm(z)}</dd></div>
      <div><dt>Weight, about</dt><dd>{file && (file.notes.grams < 950 ? `${Math.round(file.notes.grams / 10) * 10} g` : `${(file.notes.grams / 1000).toFixed(1)} kg`)}</dd></div>
    </dl>
  );
}

function Choice<T extends string>({ name, legend, value, options, onChange, help }: { name: string; legend: string; value: T; options: [T, string][]; onChange: (v: T) => void; help?: string }) {
  return (
    <fieldset className="field" style={{ border: 0, padding: 0, minInlineSize: 0 }}>
      <legend style={{ padding: 0, marginBottom: "0.35rem" }}><strong>{legend}</strong></legend>
      <div className="choice">
        {options.map(([v, label]) => (
          <label key={v}><input type="radio" name={name} checked={v === value} onChange={() => onChange(v)} /><span>{label}</span></label>
        ))}
      </div>
      {help && <span className="soft">{help}</span>}
    </fieldset>
  );
}

/** Downloads. The booklet is drawn on request, which takes a few seconds. */
export function Files({ model }: { model: BrickModel }) {
  const [booklet, setBooklet] = useState(model.booklet);
  const { problem, run } = useAction();
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);
  useEffect(() => setBooklet(model.booklet), [model]);
  const at = `/api/models/${model.id}`;
  const fetchBooklet = () => run(async () => {
    let m = await api.wantBooklet(model.id);
    setBooklet(m.booklet);
    while (m.booklet === "waiting" && alive.current) {
      await new Promise((r) => setTimeout(r, 900));
      m = await api.modelState(model.id);
    }
    if (!alive.current) return;
    setBooklet(m.booklet);
    if (m.booklet !== "ready") throw new Error("The booklet couldn't be made. Try again.");
    location.assign(`${at}/instructions.pdf`);
  });
  return (
    <section>
      <h3 style={{ marginBottom: "0.3rem" }}>Downloads</h3>
      {problem && <Notice bad><p>{problem}</p></Notice>}
      <ul className="files">
        <li>
          {booklet === "ready"
            ? <a href={`${at}/instructions.pdf`}><span>Instruction booklet</span><span className="soft">PDF</span></a>
            : <button disabled={booklet === "waiting"} onClick={fetchBooklet}><span>{booklet === "waiting" ? "Drawing the booklet" : "Instruction booklet"}</span><span className="soft">PDF</span></button>}
        </li>
        <li><a href={`${at}/bricklink.xml`}><span>BrickLink wanted list</span><span className="soft">XML</span></a></li>
        <li><a href={`${at}/rebrickable.csv`}><span>Rebrickable parts list</span><span className="soft">CSV</span></a></li>
        <li><a href={`${at}/parts.csv`}><span>Parts as a spreadsheet</span><span className="soft">CSV</span></a></li>
        <li><a href={`${at}/model.ldr`}><span>Model for BrickLink Studio</span><span className="soft">LDraw</span></a></li>
      </ul>
    </section>
  );
}

export function Parts({ model }: { model: BrickModel }) {
  const { value: rows } = useLive<PartRow[]>(() => api.parts(model.id), [model.id]);
  if (!rows) return null;
  const kinds = new Set(rows.map((r) => r.colour)).size;
  return (
    <section className="stack" style={{ gap: "0.7rem" }}>
      <h3>Parts</h3>
      <p className="soft">{count(rows.length, "different piece")} in {count(kinds, "colour")}.</p>
      <ul className="parts">
        {rows.map((r) => (
          <li key={`${r.part}-${r.colour}`}>
            <img src={pieceImage(r.name.startsWith("Brick") ? "brick" : "plate", r.name.replace(/^\w+ /, "").replace(" × ", "x"), r.hex)} alt="" />
            <strong>{r.quantity}×</strong>
            {r.name}<br /><span className="soft">{r.colour}, {r.part}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Share({ build, model, change }: { build: Build; model: BrickModel; change: (b: Build) => void }) {
  const { busy, problem, run } = useAction();
  const [copied, setCopied] = useState(false);
  const link = build.share && `${location.origin}/m/${build.share.slug}`;
  const send = (url: string) => run(async () => {
    const data = { title: build.title || "A brick model", url };
    if (navigator.share && matchMedia("(pointer: coarse)").matches) {
      await navigator.share(data).catch((e) => { if (e.name !== "AbortError") throw e; });
    } else {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
    }
  });
  return (
    <section className="stack" style={{ gap: "0.6rem" }}>
      <h3>Share</h3>
      {problem && <Notice bad><p>{problem}</p></Notice>}
      {link && build.share?.model === model.id ? (
        <>
          <p>Anyone with this link can see and build this model: <a href={link} style={{ overflowWrap: "anywhere" }}>{link.replace(/^https?:\/\//, "")}</a></p>
          <div className="row">
            <button className="button plain" onClick={() => send(link)}>{copied ? "Copied" : "Send the link"}</button>
            <button className="textbutton" disabled={busy} onClick={() => run(async () => { await api.unshare(build.id); change({ ...build, share: null }); })}>Stop sharing</button>
          </div>
        </>
      ) : (
        <>
          <p className="soft">{link ? "The link shows another version of this model." : "Only you can see this. Photos are never shared."}</p>
          <button className="button plain" style={{ justifySelf: "start" }} disabled={busy} onClick={() => run(async () => {
            const { slug } = await api.share(build.id, model.id);
            change({ ...build, share: { slug, model: model.id } });
          })}>{link ? "Show this version instead" : "Make a link"}</button>
        </>
      )}
    </section>
  );
}
