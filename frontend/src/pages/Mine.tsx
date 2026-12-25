import { api } from "../api";
import { useLive } from "../hooks";
import { Link } from "../router";
import { count, Notice, Top, useTitle } from "../ui";

const WORD = { draft: "Not finished", working: "Being made", failed: "Didn't work", ready: "" };

export default function Mine() {
  useTitle("My models");
  const { value: builds, error } = useLive(() => api.builds(), [], (b) => (b.some((x) => x.state === "working") ? 2000 : null));
  const { value: me } = useLive(() => api.me(), []);
  return (
    <>
      <Top />
      <main className="page stack">
        <h1 style={{ fontSize: "clamp(2.1rem, 8vw, 3rem)" }}>My models</h1>
        {error && <Notice bad><p>{error.message}</p></Notice>}
        {builds && me && !me.signed_in && builds.length > 0 && (
          <Notice><p>These are only on this device. <Link to="/account">Create an account</Link> to keep them for good and see them anywhere.</p></Notice>
        )}
        {builds?.length === 0 && (
          <>
            <p>Nothing here yet. Your first model takes about three minutes, most of it taking photos.</p>
            <Link to="/new" className="button" style={{ justifySelf: "start" }}>Photograph something</Link>
          </>
        )}
        <ul className="library">
          {builds?.map((b) => (
            <li key={b.id}>
              <Link to={b.state === "draft" ? `/photos/${b.id}` : `/b/${b.id}`}>
                <div className="cover">{b.cover ? <img src={b.cover} alt="" loading="lazy" /> : <span className="soft">{WORD[b.state]}</span>}</div>
                <h3>{b.title || "Untitled"}</h3>
                <span className="soft">{b.pieces ? count(b.pieces, "piece") : WORD[b.state]}{b.shared ? ", shared" : ""}</span>
              </Link>
            </li>
          ))}
        </ul>
        {!!builds?.length && <Link to="/new" className="button" style={{ justifySelf: "start" }}>Make another</Link>}
      </main>
    </>
  );
}
