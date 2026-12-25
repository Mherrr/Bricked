import { useEffect, useRef, useState } from "react";
import type { ModelFile } from "../api";
import { BrickScene } from "./scene";

interface Props {
  model: ModelFile | null;
  /** A step number to show the model part-built, or null for the finished model. */
  step?: number | null;
  /** Build itself once on arrival, then turn slowly. For the front page. */
  performing?: boolean;
  label: string;
}

/** The 3D view. Drag to turn, pinch or scroll to zoom. */
export default function Stage({ model, step = null, performing = false, label }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<BrickScene | null>(null);
  const [broken, setBroken] = useState(false);

  useEffect(() => {
    try {
      scene.current = new BrickScene(host.current!, { turning: performing });
    } catch {
      setBroken(true);                                  // no WebGL: the rest of the page still works
      return;
    }
    return () => {
      scene.current?.dispose();
      scene.current = null;
    };
  }, [performing]);

  useEffect(() => {
    if (!model || !scene.current) return;
    scene.current.show(model);
    if (!performing || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const start = performance.now();
    let frame = 0, shown = -1;
    const build = () => {
      const t = Math.min(1, (performance.now() - start) / 4200);
      const now = Math.floor(t * (model.steps - 1));
      if (now !== shown) scene.current?.step((shown = now), false);
      if (t < 1) frame = requestAnimationFrame(build);
      else scene.current?.step(null);
    };
    build();
    return () => cancelAnimationFrame(frame);
  }, [model, performing]);

  useEffect(() => {
    if (!model || performing) return;
    scene.current?.release();
    scene.current?.step(step);
  }, [model, step, performing]);

  return (
    <div className="stage" ref={host} role="img" aria-label={label}>
      {broken && <p className="stage-note">This browser can't show 3D. You can still download the instructions.</p>}
    </div>
  );
}
