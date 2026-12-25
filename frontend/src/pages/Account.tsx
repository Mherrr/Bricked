import { type FormEvent, useState } from "react";
import { api } from "../api";
import { useAction, useLive } from "../hooks";
import { go } from "../router";
import { Notice, Top, Twice, useTitle } from "../ui";

export default function Account() {
  useTitle("Account");
  const { value: me, setValue } = useLive(() => api.me(), []);
  const [joining, setJoining] = useState(true);
  const { busy, problem, run, setProblem } = useAction();
  const send = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const [email, password] = [String(form.get("email")), String(form.get("password"))];
    void run(async () => {
      await (joining ? api.signUp(email, password) : api.signIn(email, password));
      go("/mine");
    });
  };
  if (!me) return <Top />;
  if (me.signed_in) {
    return (
      <>
        <Top />
        <main className="page narrow stack">
          <h1>Account</h1>
          <p>You're signed in as <strong>{me.email}</strong>.</p>
          {problem && <Notice bad><p>{problem}</p></Notice>}
          <button className="button plain" style={{ justifySelf: "start" }} disabled={busy} onClick={() => run(async () => setValue(await api.signOut()))}>Sign out</button>
          <div style={{ paddingTop: "1.5rem" }}>
            <Twice label="Delete my account and models" sure="Tap again to delete everything for good" onYes={() => run(async () => { await api.deleteAccount(); go("/"); })} />
          </div>
        </main>
      </>
    );
  }
  return (
    <>
      <Top />
      <main className="page narrow stack">
        <h1>{joining ? "Keep your models" : "Sign in"}</h1>
        <p>{joining ? "Create an account to see your models on any device. The ones you've already made come with you." : "Models you made on this device will be added to your account."}</p>
        {problem && <Notice bad><p>{problem}</p></Notice>}
        <form className="stack" onSubmit={send}>
          <label className="field"><strong>Email</strong><input name="email" type="email" autoComplete="email" required maxLength={254} /></label>
          <label className="field">
            <strong>Password</strong>
            <input name="password" type="password" autoComplete={joining ? "new-password" : "current-password"} minLength={8} maxLength={200} required />
            {joining && <span className="soft">At least 8 characters.</span>}
          </label>
          <button className="button" style={{ justifySelf: "start" }} aria-busy={busy} disabled={busy}>{joining ? "Create account" : "Sign in"}</button>
        </form>
        <button className="textbutton" style={{ justifySelf: "start" }} onClick={() => { setJoining(!joining); setProblem(null); }}>
          {joining ? "I already have an account" : "I don't have an account yet"}
        </button>
      </main>
    </>
  );
}
