import { lazy, Suspense } from "react";
import { api } from "../api";
import { useLive } from "../hooks";
import { Link } from "../router";
import { Top, useTitle } from "../ui";
import { Facts, Files, Parts } from "./Result";

const Stage = lazy(() => import("../three/Stage"));

export default function Shared({ slug }: { slug: string }) {
  const { value, error } = useLive(async () => {
    const found = await api.shared(slug);
    return { ...found, file: await api.modelFile(found.model.id) };
  }, [slug]);
  useTitle(value?.title || "A brick model");
  if (error) {
    return <><Top /><main className="page narrow stack"><h1>This link doesn't work any more</h1><p>{error.message}</p><Link to="/new" className="button">Make your own</Link></main></>;
  }
  return (
    <>
      <Top><Link to="/new">Make your own</Link></Top>
      <main className="result">
        <Suspense fallback={<div className="stage" />}><Stage model={value?.file ?? null} label="A shared brick model. Drag to turn it." /></Suspense>
        {value && (
          <div className="panel">
            <h1 style={{ fontSize: "clamp(1.8rem, 7vw, 2.4rem)" }}>{value.title || "A brick model"}</h1>
            <Facts file={value.file} />
            <Link to={`/m/${slug}/build`} className="button wide">Build it step by step</Link>
            <Files model={value.model} />
            <Parts model={value.model} />
          </div>
        )}
      </main>
    </>
  );
}
