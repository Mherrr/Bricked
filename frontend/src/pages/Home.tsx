import { lazy, Suspense } from "react";
import type { ModelFile } from "../api";
import { useLive } from "../hooks";
import { Link } from "../router";
import { Top, useTitle } from "../ui";

const Stage = lazy(() => import("../three/Stage"));

export default function Home() {
  useTitle("");
  const sample = useLive<ModelFile>(() => fetch("/home/cup.json").then((r) => r.json()), []);
  return (
    <>
      <Top />
      <main className="page">
        <section className="hero">
          <h1>Flick it & brick it</h1>
          <Suspense fallback={<div className="stage" />}>
            <Stage model={sample.value} performing label="A paper cup with a straw, rebuilt in bricks. Drag to turn it." />
          </Suspense>
          <div className="copy stack">
            <p className="lead">
              Photograph something from all sides and get a brick model of it you can really build,
              with a parts list and step-by-step instructions.
            </p>
            <Link to="/new" className="button">Photograph something</Link>
          </div>
        </section>

        <ol className="leaf" style={{ padding: 0 }}>
          <li>
            <span className="n" aria-hidden="true">1</span>
            <div className="text">
              <h2>Take 16 photos</h2>
              <p>Go round once with the phone low and once with it high, an eighth of a turn at a time. The app finds the object, whatever is behind it.</p>
            </div>
            <div className="pic callout shots">
              {Array.from({ length: 16 }, (_, i) => <img key={i} src={`/home/cut-${i}.jpg`} alt="" width={150} height={200} loading="lazy" />)}
            </div>
          </li>
          <li>
            <span className="n" aria-hidden="true">2</span>
            <div className="text">
              <h2>Pick a size</h2>
              <p>From a palm-sized model of about 50 pieces to a shelf piece of a few thousand. Every piece is one LEGO has sold in that colour since 2020, and the model holds together in one part.</p>
            </div>
            <img className="pic" src="/home/sizes.png" alt="The same cup at three sizes: 12, 20 and 32 studs tall" width={1200} height={620} loading="lazy" />
          </li>
          <li>
            <span className="n" aria-hidden="true">3</span>
            <div className="text">
              <h2>Build it</h2>
              <p>Follow along on your phone or print the booklet. Order the pieces from BrickLink or Rebrickable with one file.</p>
            </div>
            <img className="pic callout" src="/home/step.png" alt="An instruction step with the new pieces outlined in red" width={1200} height={620} loading="lazy" />
          </li>
        </ol>

        <section className="suits">
          <div>
            <h3>Comes out well</h3>
            <ul>
              <li>Solid things with a clear outline: mugs, toys, shoes, lamps, chairs</li>
              <li>Bold colours and simple patterns</li>
              <li>Even light, with some space around the object</li>
            </ul>
          </div>
          <div>
            <h3>Hard to photograph</h3>
            <ul>
              <li>Clear glass, mirrors, hair and fur</li>
              <li>Anything that moves or sags when you turn it</li>
              <li>Deep hollows. Photos of the outside can't show them, but a 3D scan can.</li>
            </ul>
          </div>
        </section>
      </main>
      <footer className="foot">
        <p>Your photos are deleted after 24 hours. Models stay private unless you share them.</p>
        <p>LEGO® is a trademark of the LEGO Group, which does not sponsor, authorise or endorse this site.</p>
      </footer>
    </>
  );
}
