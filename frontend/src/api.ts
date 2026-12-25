/** Everything the server says and accepts, and the calls to it. */

export type Style = "bricks" | "plates";
export type Stand = "auto" | "always" | "never";
export interface Wish { size: number; style: Style; stand: Stand }

export interface Photo {
  id: string;
  position: number;
  ring: number | null;
  state: "waiting" | "ready" | "failed";
  problem: string | null;
  preview: string;
}

export interface BrickModel extends Wish {
  id: string;
  state: "waiting" | "ready" | "failed";
  pieces: number | null;
  booklet: "none" | "waiting" | "ready";
}

export interface Brief {
  id: string;
  title: string;
  state: "draft" | "working" | "ready" | "failed";
  source: "photos" | "scan";
  created_at: string;
  shared: boolean;
  photos: number;
  pieces: number | null;
  cover: string | null;
}

export interface Build extends Omit<Brief, "photos"> {
  turntable: boolean;
  stage: "" | "queued" | "cutout" | "cameras" | "shape" | "bricks";
  progress: number;
  error: string | null;
  photos: Photo[];
  models: BrickModel[];
  report: { used: number; total: number; rough: boolean; left_out: number[] } | null;
  ahead: number;
  photos_until: string | null;
  share: { slug: string; model: string } | null;
}

export interface Me { signed_in: boolean; email: string | null }

/**
 * `bricks` holds ten numbers a piece: x, y, z, width, depth, height, colour, piece, step, clipped on from below.
 * `step_section` says what each step builds: 0 is the model itself, 1, 2, ... a section that is joined on later.
 * `joins` says for section 1, 2, ... what it goes into, and in which step.
 */
export interface ModelFile {
  size: number;
  style: Style;
  dims: [number, number, number];
  millimetres: [number, number, number];
  steps: number;
  step_section: number[];
  joins: [into: number, step: number][];
  notes: { stand: boolean; stands: boolean; tips_at_degrees: number; grams: number; separate_parts: number };
  colours: Record<string, { name: string; hex: string }>;
  pieces: Record<string, { kind: "brick" | "plate" | "stand"; size: string; part: string }>;
  bricks: number[];
}

export interface PartRow { quantity: number; name: string; colour: string; hex: string; piece: number; colour_index: number; part: string }

export interface ShotFacts { position: number; ring?: number; angle?: number; heading?: number; tilt?: number; roll?: number }

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const form = body instanceof FormData;
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body && !form ? { "Content-Type": "application/json" } : undefined,
      body: form ? body : body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError(0, "You seem to be offline. Check your connection and try again.");
  }
  if (!response.ok) {
    const detail = await response.json().then((d) => d.detail, () => null);
    throw new ApiError(response.status, typeof detail === "string" ? detail : "That didn't work. Try again.");
  }
  return response.json();
}

export const api = {
  me: () => call<Me>("GET", "/me"),
  signUp: (email: string, password: string) => call<Me>("POST", "/signup", { email, password }),
  signIn: (email: string, password: string) => call<Me>("POST", "/login", { email, password }),
  signOut: () => call<Me>("POST", "/logout"),
  deleteAccount: () => call<Me>("DELETE", "/me"),

  builds: () => call<Brief[]>("GET", "/builds"),
  newBuild: (turntable: boolean) => call<Build>("POST", "/builds", { turntable }),
  build: (id: string) => call<Build>("GET", `/builds/${id}`),
  change: (id: string, what: { title?: string; turntable?: boolean }) => call<Build>("PATCH", `/builds/${id}`, what),
  remove: (id: string) => call<unknown>("DELETE", `/builds/${id}`),
  start: (id: string, wish: Wish) => call<Build>("POST", `/builds/${id}/start`, wish),

  addPhoto(id: string, photo: Blob, facts: ShotFacts, exif?: Blob | null) {
    const form = new FormData();
    form.append("file", photo, "photo.jpg");
    form.append("facts", JSON.stringify(facts));
    if (exif) form.append("exif", exif, "exif.bin");
    return call<Photo>("POST", `/builds/${id}/photos`, form);
  },
  removePhoto: (id: string, photo: string) => call<unknown>("DELETE", `/builds/${id}/photos/${photo}`),
  addScan(id: string, file: File) {
    const form = new FormData();
    form.append("file", file, file.name);
    return call<Build>("POST", `/builds/${id}/scan`, form);
  },

  wantModel: (id: string, wish: Wish) => call<BrickModel>("POST", `/builds/${id}/models`, wish),
  modelState: (model: string) => call<BrickModel>("GET", `/models/${model}/state`),
  modelFile: (model: string) => call<ModelFile>("GET", `/models/${model}/model.json`),
  parts: (model: string) => call<PartRow[]>("GET", `/models/${model}/parts.json`),
  wantBooklet: (model: string) => call<BrickModel>("POST", `/models/${model}/booklet`),
  share: (id: string, model: string) => call<{ slug: string }>("POST", `/builds/${id}/share`, { model }),
  unshare: (id: string) => call<unknown>("DELETE", `/builds/${id}/share`),
  shared: (slug: string) => call<{ title: string; model: BrickModel }>("GET", `/shared/${slug}`),
};
