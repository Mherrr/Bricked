import { type ComponentType, lazy, type ReactNode, StrictMode, Suspense } from "react";
import { createRoot } from "react-dom/client";
import { match, usePath } from "./router";
import { Top } from "./ui";
import Home from "./pages/Home";
import "./styles.css";

// The camera, the 3D viewer and the rest load when they are first needed.
const Start = lazy(() => import("./pages/Start"));
const Shoot = lazy(() => import("./pages/Shoot"));
const Review = lazy(() => import("./pages/Review"));
const Result = lazy(() => import("./pages/Result"));
const Guide = lazy(() => import("./pages/Guide"));
const Shared = lazy(() => import("./pages/Shared"));
const Mine = lazy(() => import("./pages/Mine"));
const Account = lazy(() => import("./pages/Account"));

const routes: [string, ComponentType<Record<string, string>>][] = [
  ["/", Home as ComponentType],
  ["/new", Start as ComponentType],
  ["/shoot/:id", Shoot as unknown as ComponentType<Record<string, string>>],
  ["/photos/:id", Review as unknown as ComponentType<Record<string, string>>],
  ["/b/:id", Result as unknown as ComponentType<Record<string, string>>],
  ["/b/:id/build", Guide as unknown as ComponentType<Record<string, string>>],
  ["/m/:slug", Shared as unknown as ComponentType<Record<string, string>>],
  ["/m/:slug/build", Guide as unknown as ComponentType<Record<string, string>>],
  ["/mine", Mine as ComponentType],
  ["/account", Account as ComponentType],
];

function App(): ReactNode {
  const path = usePath();
  for (const [pattern, Page] of routes) {
    const found = match(pattern, path);
    if (found) return <Suspense fallback={null}><Page key={Object.values(found)[0] ?? pattern} {...found} /></Suspense>;
  }
  return (
    <>
      <Top />
      <main className="page narrow stack">
        <h1>There's no page here</h1>
        <p>The link may be old, or the model may have been deleted.</p>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
