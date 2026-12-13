# Bricked — Technical Overview

*Derived from the source code on `master` and checked line by line on 2026-12-12. Where this file and the code disagree, the code is authoritative. Measured figures are in [`BENCHMARK.md`](BENCHMARK.md).*

---

## What it is

Bricked is a full-stack web app that turns ordinary photos of a physical object into a buildable LEGO model and parts list.

A user uploads 4–16 photos taken while turning the object on a plain backdrop. The backend segments the object out of each photo with YOLO11x-seg, carves a 3D shape from the silhouettes (visual hull, hand-written NumPy, no camera calibration), converts it to a brick-proportioned voxel grid sized to 28 studs, packs the voxels into real LEGO brick footprints in real LEGO colours, and returns an interactive 3D model and a parts list. Every intermediate stage (masks, point cloud, voxel grid, brick layout) renders in the browser as the pipeline runs.

The frontend is themed as a pirate / deep-sea build console ("Flick it & Brick it").

**Award:** Most Technical category winner, FullyHacks 2026 (confirmed on Devpost; team listed as Eli Becker, Mher Sahakyan, Evan Miller).

**Headline results** (current code vs the original, 19-object synthetic ground-truth benchmark, 8 photos per object; full tables in [`BENCHMARK.md`](BENCHMARK.md)):

- 3D hull IoU 0.398 → 0.491 (+23%); objects above 0.5 IoU 6 → 12
- Brick-colour error ΔE 20.2 → 12.8 (−37%)
- Upload → finished model through the API 72.6 s → 9.3 s (7.8×)
- Point cloud stored per run 541 MB → 7.5 MB (72×); `GET /pointcloud` 10.5 s → 0.15 s (70×)
- Voxelization 22.2 s → 0.32 s (69×)
- Studs per brick 3.12 → 4.16; bricks bonded to ≥ 2 below 38% → 75%
- Palette 19 → 52 real LEGO colours

**Scale (master):** ~3,800 lines: ~2,120 Python backend app, ~800 JSX frontend, ~560 Python benchmark suite, ~250 unit tests, ~170 CLI debug viewer. **History:** initial build 2026-04-18 → 04-19 (27 commits on the team repo, feature branches merged via PR), then a benchmark-driven accuracy and performance pass, 2026-09-15 → 09-25.

---

## Architecture

```
┌──────────────────────┐        HTTP         ┌──────────────────────┐
│  React 19 SPA        │ ──────────────────> │  FastAPI (async)     │
│  Vite 7 · Tailwind 3 │ <────────────────── │  5 service modules   │
│  Three.js viewers    │       JSON          │  3 routers           │
└──────────────────────┘                     └──────────┬───────────┘
                                                        │ Motor (async)
                                                        v
                                             ┌──────────────────────┐
                                             │  MongoDB             │
                                             │  · runs collection   │
                                             │  · GridFS (blobs)    │
                                             └──────────────────────┘
```

Two tiers, no job queue, no authentication. Each pipeline stage is its own HTTP endpoint; the client calls them in sequence and fetches visualization data between stages, so the UI fills in progressively.

### Repository layout

```
backend/
├── app/
│   ├── main.py                       FastAPI app, CORS (localhost:5173 only), lifespan DB hooks
│   ├── config.py                     MONGO_URI, MONGO_DB, 50 MB limit, MIME allowlist
│   ├── database.py                   Motor client + GridFS bucket "images" (certifi TLS for TLS URIs only)
│   ├── routers/
│   │   ├── uploads.py                create run, fetch run, stream image
│   │   ├── pipeline.py               segment / reconstruct / voxelize / lego triggers
│   │   └── model.py                  model, parts, pointcloud, voxels, status
│   └── services/
│       ├── upload_service.py         validation, HEIC → JPEG, GridFS storage
│       ├── segmentation_service.py   YOLO11x-seg, touching-mask merge, fill-ratio gate
│       ├── reconstruction_service.py visual hull carving, view poses, white balance, colour sampling
│       ├── voxel_service.py          stud-space voxelization + simplification
│       └── lego_service.py           52-colour palette, quantization, bond-aware packing
├── tests/test_pipeline.py            15 unit tests, all passing (run in CI)
├── visualize_pointcloud.py           CLI debug viewer (matplotlib)
└── requirements.txt
benchmark/
├── render_turntable.py               synthetic turntable captures + ground truth
├── evaluate.py                       accuracy / structure / colour / timing per stage
├── e2e_api.py                        end-to-end latency through the HTTP API
├── report.py                         before/after markdown tables
└── results/                          orig* (original), new* (reverted segmenter), current* (master)
TestImageSet/                         16 real photos of one object, numbered in capture order
frontend/src/main.jsx                 all components + three Three.js viewers
docs/                                 BRICKED_OVERVIEW.md (this file), BENCHMARK.md
```

---

## State model

MongoDB is the pipeline's state machine. One `runs` document tracks a job:

```
uploaded → segmenting → segmented → reconstructing → reconstructed
         → voxelizing → voxelized → converting → complete
                                                     └─ failed (from any stage)
```

Each stage loads the run and **rejects with HTTP 409 unless `status` is the expected predecessor**, writes an in-progress status and `*_started_at`, then on success writes the terminal status, a result sub-document and `*_completed_at`; on exception it writes `status: "failed"` plus the error and returns HTTP 500. Result endpoints gate on `status == "complete"` (model, parts) or on the relevant sub-document (pointcloud, voxels). Every route validates IDs as BSON `ObjectId`s (400 on a malformed one).

| Field | Written by | Contents |
|---|---|---|
| `status`, `error` | every stage | current state, last failure |
| `created_at` | upload | UTC timestamp |
| `images[]` | upload | `file_id`, `filename`, `original_filename`, `size`, `content_type` |
| `segmented_images[]` | segment | `view_index`, `original_file_id`, `segmented_file_id`, `filename`, `detection{fill_ratio, confidence, box, merged_masks}` |
| `skipped_images[]` | segment | `filename`, human-readable `reason` |
| `reconstruction` | reconstruct | `point_cloud_file_id`, `point_count`, `method: "visual_hull"`, `grid_size: 256` |
| `voxelization` | voxelize | `voxel_file_id`, `voxel_count`, `voxel_size`, `stud_span: 28` |
| `lego` | lego | `model_file_id`, `brick_count`, `parts_list[]` |

Binary and bulk-JSON artifacts never live in the document: originals, segmented RGBA PNGs, `point_cloud.json`, `voxels.json` and `model.json` all go to **GridFS**.

---

## The pipeline

### 1 — Upload (`upload_service.py`)

1–20 files per request (the UI enforces 4–16). MIME allowlist `jpeg, png, webp, heic, heif`; 50 MB per file. Browsers often send iPhone photos as `application/octet-stream`, so HEIC detection also checks the extension; HEIC/HEIF is transcoded to JPEG (quality 95) with `pillow-heif` before storage, and both original and stored names are kept. The run document is inserted first to get an ID, then each image is stored to GridFS tagged with that `run_id`. **Upload order is preserved and later sets each photo's assumed camera bearing.**

### 2 — Segmentation (`segmentation_service.py`)

**Ultralytics YOLO11x-seg** on every frame (model cached with `@lru_cache(maxsize=1)`, inference in a thread executor). Pre-processing: CLAHE on the L channel (clip 2.5, 8×8 tiles) and an unsharp mask (σ = 2.0, weights 1.4 / −0.4). Detection at `conf=0.35`, one retry at `conf=0.10` if nothing is found.

**Touching detections are merged:** the largest mask seeds the selection, and every detection whose box overlaps or sits within 2% of the image's longer side is unioned in, transitively. YOLO reports a cup and the straw in it as two objects; keeping only the largest amputated real geometry.

The merged mask is gated on **bounding-box fill ratio ∈ [0.30, 0.98]**. A rejected photo is **skipped, not fatal**, with a human-readable reason shown in the UI; the stage fails only if fewer than 2 photos survive. Output: one RGBA PNG per surviving photo (mask as alpha) and its `view_index` (position in the capture), so a rejected photo leaves a gap in the bearings instead of shifting later photos.

> A class-agnostic alternative (quadratic CIE-LAB backdrop fit + GrabCut, YOLO fallback) was built on 2026-09-24, scored 0.983 mask IoU on synthetic renders, and was **reverted** on 2026-09-25 after it engaged on only 6 of 16 real photographs. None of its code remains. See [Segmenter selection](BENCHMARK.md#segmenter-selection).

### 3 — Reconstruction (`reconstruction_service.py`)

Method `visual_hull`: **silhouette-based space carving**, not Structure-from-Motion. No feature matching, essential-matrix estimation or bundle adjustment anywhere. Camera construction, projection and carving are hand-written NumPy.

**Camera model.** Turntable: cameras on a circle of radius 3.0 around the Y axis, looking at the origin, at 0.3 rad (~17°) elevation. `_build_camera()` builds `R|t` from a look-at basis whose axes match pixel coordinates (camera +X = image right, +Y = image down), swapping the up-vector near vertical views.

**View poses.** Bearing = `2π · (view_index mod per_ring) / per_ring`, from upload position. An even upload of **12 or more** photos is read as **two rings**: first half level (0.3 rad), second half from above (0.8 rad, ~45°) at the same bearings, matching the UI's "8 level + 8 from above" instructions.

**Silhouette normalization.** Each mask gets a 5×5 morphological close, then is resampled to 512 px from a square crop window **shared across all views** (the union of all silhouette boxes, padded 10%), so every view has the same pixel scale; if image sizes differ it falls back to a common window size centred per view. Focal length is derived analytically, `f = 512 / (2·(1 + 2·0.10)) · 3.0`, so no intrinsics or calibration are needed. Each silhouette also yields a concavity mask (inside its convex hull, outside the silhouette) and gets a 2 px dilation as an error margin.

**Carving.** A **256³ grid (16.7 M voxels)** processed in **4 M-voxel chunks** with coordinates generated lazily from flat indices. Views are applied one at a time to **surviving voxels only**: a voxel is dropped as soon as it can no longer reach the vote threshold or it falls in the concavity zone of 2 views. **The vote threshold is 80% of views** (`MIN_VOTE_FRAC = 0.8`; for 8 photos a voxel may miss one view). It was strict 100% intersection on 2026-09-24 and was changed to 0.8 in commit `7552be0` (2026-09-25); the benchmark's "current" column was measured with 0.8. A 3D largest-connected-component filter removes satellite blobs.

**Surface-only output.** Only the hull's surface shell (voxels with an empty 6-neighbour) is serialized; the voxel stage refills the solid. This is what cut the stored point cloud from ~5.0 M points (541 MB JSON) to ~107 k (7.5 MB).

**Colour.** Three corrections from `7552be0`, each traced from a real run's voxel data (a grey-and-white shoe sampled at mean RGB 182, 159, 118, i.e. R−B = +65):
1. **White balance from the backdrop:** per-channel gains rescale the backdrop's median colour (taken around the silhouettes) to a neutral grey, clamped to [1/1.8, 1.8], skipped if fewer than 5,000 backdrop pixels are visible. The backdrop, not the object, is the reference, because a grey-world estimate on a red object concludes the light is red.
2. **One multiplicative saturation gain (×1.25)** at sampling time. Previously saturation was boosted twice (×1.8 + 25 here, then ×1.5 in voxelization) and the +25 gave zero-saturation pixels a hue.
3. **Neutral-safe matching** in the LEGO stage (below).

Each surface voxel takes its colour from the single view with the **smallest camera-space depth** (the camera most directly facing it), which prevents cross-view bleed.

**Tunables:** `GRID_SIZE=256`, `CAMERA_DISTANCE=3.0`, `CAMERA_ELEVATION=0.3`, `HIGH_ELEVATION=0.8`, `TWO_RING_MIN=12`, `NORM_SIZE=512`, `NORM_PAD=0.10`, `DILATION_PX=2`, `THIN_OPEN_PX=0`, `CONCAVITY_VETO=2`, `MIN_VOTE_FRAC=0.8`, `SATURATION_GAIN=1.25`, `WB_MAX_GAIN=1.8`, `NORMALIZATION="shared_crop"`, `_PROJ_CHUNK=4_000_000`.

### 4 — Voxelization (`voxel_service.py`)

1. **Stud space:** Y divided by 1.2 (a LEGO brick is 1.2× as tall as its stud pitch), so each cell is one stud wide and one brick tall and the model keeps real proportions (cubic cells built models 20% too tall).
2. **Size:** pitch chosen so the longest side is **28 studs**, independent of photo framing.
3. **Open3D** `VoxelGrid.create_from_point_cloud` with averaged colours (no second saturation boost).
4. **Solid fill** (`binary_fill_holes`) of the surface shell.
5. **Gaussian smoothing** (σ = 0.2) re-binarized at 0.45.
6. Morphological opening only if `OPEN_ITERS > 0` (it is 0, and SciPy treats `iterations=0` as "until stable", which used to erode the whole grid).
7. **Largest connected component**, falling back to the unsimplified grid if simplification empties it.
8. **Colour fill:** one Euclidean distance transform with `return_indices` gives every voxel, interior included, the colour of its nearest coloured cell.

No statistical outlier removal (measured to strip thin real parts).

### 5 — LEGO conversion (`lego_service.py`)

**Palette: 52 real LEGO colours** with Rebrickable hex values, pre-converted to CIE-LAB: the original 36 (reds, blues, yellows/oranges, greens, neutrals, browns/skin tones, pinks/purples) plus 3 neutrals that fill holes in the grey ramp (Very Light Bluish Gray, Flat Silver, Pearl Dark Gray) and 13 more solids (Green, Medium Green, Dark Turquoise, Dark Blue Violet, Dark Purple, Lavender, Dark Pink, Light Pink, Sand Red, Brown, Pearl Gold, Medium Orange, Bright Light Yellow). The neutral ramp has 7 lightness levels.

**Neutral-safe nearest colour:** a sample with LAB chroma < 18 is matched only against palette entries with chroma < 12, so a grey surface cannot land on Dark Tan or Sand Green.

**Dominant palette:** colours of the **visible** voxels are clustered in LAB (k = 6, `scipy.cluster.vq.kmeans`), each centroid is mapped to its nearest LEGO colour, and every visible voxel is quantized against that restricted set, so stray noise cannot add phantom colours.

**Bond-aware greedy packing,** layer by layer in Y:
- Footprints 2×4, 2×3, 2×2, 1×4, 1×3, 1×2, 1×1, **in both orientations**.
- A footprint is accepted only if all visible cells under it share one quantized colour; **hidden interior cells are colour wildcards**. Interior-only bricks take the model's most common colour.
- Score = `area + 3.0 × (distinct bricks bridged in the layer below)`; even and odd layers alternate preferred orientation and scan order, producing a **running bond** instead of stacked columns.

**Output:** bricks (`x, y, z, width, depth, height, type, color, color_name`) plus overall dimensions, stored as `model.json` in GridFS, and a parts list aggregated by `(type, color_name, color)`.

---

## API surface

All routes under `/api`. Pipeline triggers return `202`.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/uploads/runs` | `multipart/form-data` field `images`, 1–20 files; creates the run (201) |
| `GET` | `/api/uploads/runs/{run_id}` | full run document |
| `GET` | `/api/uploads/images/{file_id}` | streams an image from GridFS chunk by chunk |
| `POST` | `/api/runs/{run_id}/segment` | YOLO11x-seg segmentation |
| `POST` | `/api/runs/{run_id}/reconstruct` | visual hull carving |
| `POST` | `/api/runs/{run_id}/voxelize` | stud-space voxelization |
| `POST` | `/api/runs/{run_id}/lego` | brick packing + parts list |
| `GET` | `/api/runs/{run_id}/status` | status + last error (unused by the frontend) |
| `GET` | `/api/runs/{run_id}/model` | brick layout + dimensions (requires `complete`) |
| `GET` | `/api/runs/{run_id}/parts` | parts list + brick count (requires `complete`) |
| `GET` | `/api/runs/{run_id}/pointcloud` | point cloud **sub-sampled to ≤ 8,000 points** |
| `GET` | `/api/runs/{run_id}/voxels` | voxels (≤ 12,000) + `voxel_size`, `stud_span` |
| `GET` | `/` | health check |

---

## Frontend (`frontend/src/main.jsx`)

**Stack:** React 19, Vite 7, Tailwind CSS 3, Three.js 0.184.

- **Shared scene factory** `makeScene()`: `WebGLRenderer` (alpha, pixel ratio capped at 2), perspective camera, `OrbitControls` with damping and auto-rotate that stops the first time the user grabs the scene, a `ResizeObserver`, and a `dispose()` that cancels the animation frame, disconnects the observer, removes the canvas and frees GPU resources, so re-renders do not leak WebGL contexts.
- **Three viewers:** point cloud (`THREE.Points` over position/colour buffers; HSL height ramp when uncoloured; axes, origin marker, grid, legend); voxel grid (one `InstancedMesh`, cells at true 1.2 brick height, auto-framed); LEGO model (one `InstancedMesh` where each instance's scale encodes the brick footprint, so the whole model is one draw call).
- **Upload panel:** click or drag-and-drop, thumbnails with sizes, removal, de-duplication by `name-size`, `URL.revokeObjectURL` cleanup, live 4–16 validation, and capture instructions (plain backdrop, 8 shots level turning 45° clockwise, 8 more from above, upload in order).
- **Orchestration:** `uploadImages()` runs upload → segment → reconstruct → fetch point cloud → voxelize → fetch voxels → lego → fetch model, with a five-step progress panel, non-fatal visualization fetches, and backend `detail` messages surfaced as errors.
- **Results:** segmented masks with colour-coded fill-ratio badges, skipped photos with reasons, point cloud and voxel bays, brick count, stud dimensions, 3D model, and a parts list with colour swatches.
- **Theme:** custom Tailwind `shadow-abyss` and `scan-lines`, dark amber palette, pirate-voiced copy. (One heading still says "8–16 images" while the validator allows 4–16.)

---

## Testing and benchmarking

**Unit tests:** `backend/tests/test_pipeline.py`, 15 pytest tests, no MongoDB, YOLO weights or PyTorch required (`backend/requirements-test.txt`). All pass, and GitHub Actions (`.github/workflows/ci.yml`) runs them plus a production frontend build on every push and pull request. They cover: camera axes match pixel axes; bearings keep gaps for skipped photos; two-ring pose assignment; shared-scale cropping; hull carving on an analytic elongated box (keeps > 90% of the object at the shipped 80% vote, IoU > 0.8 at strict intersection); point-list round trip; merging of detections YOLO reports separately, including transitive merges and exclusion of unrelated objects; the fill-ratio gate; backdrop white balance correcting a warm illuminant regardless of the object's colour; neutral greys matching only grey bricks; a hollow shell filled and sized to 28 studs; palette hex/RGB consistency; brick packing covering every voxel exactly once.

**Benchmark suite** (`benchmark/`):
- `render_turntable.py` renders 19 Khronos glTF sample assets with pyrender as turntable captures matching the backend's camera model: 960×720 JPEGs on a studio backdrop with a lighting gradient, vignette, random tint and sensor noise, plus per-photo ground-truth masks and a 64³ solid occupancy grid. Two sets: 8 photos (one ring) and 16 (two rings).
- `evaluate.py` calls the backend's own stage functions and scores segmentation (pass rate, mask IoU), 3D IoU of hull and voxels, studs per brick, bonded share, largest connected build, colour error (CIE76 ΔE between each visible voxel's sampled colour and its brick's colour) and per-stage time.
- `e2e_api.py` drives a live FastAPI + MongoDB server over HTTP and records per-request latency, GridFS storage and payload sizes.
- `report.py` prints before/after tables from `benchmark/results/`.
- `TestImageSet/` holds the 16 real photographs used for the segmenter decision.

---

## Dependencies

**Backend** (`requirements.txt`): FastAPI, Uvicorn (standard), Motor, PyMongo, certifi, python-multipart, Pillow, pillow-heif, Ultralytics, opencv-python-headless, NumPy, SciPy, Open3D, matplotlib. (Trimesh is not used and not listed.) `certifi` is passed as `tlsCAFile` only for TLS URIs (`mongodb+srv://`, `tls=true`, `ssl=true`), which fixed Atlas on machines without a CA store and let local MongoDB connect. Open3D constrains the backend to Python 3.12.

**Frontend:** react, react-dom, three, vite, @vitejs/plugin-react, tailwindcss, postcss, autoprefixer.

**Benchmark only:** pyrender, trimesh, PyOpenGL (3.1.7+ needed with NumPy 2), httpx.

**Running:** backend `uvicorn app.main:app --reload` from `backend/` (defaults `MONGO_URI=mongodb://localhost:27017`, `MONGO_DB=bricked`, port 8000, docs at `/docs`); frontend `npm install && npm run dev` → `http://127.0.0.1:5173` (override the API with `VITE_API_BASE_URL`); tests `python -m pytest -q` in `backend/`. YOLO weights download on first use.

---

## Engineering notes worth calling out

- **3D vision from first principles:** camera construction, projection, analytic focal length and chunked carving in NumPy; shared-scale cropping, pixel-axis camera convention, gap-preserving bearings and two-ring captures were added after the benchmark exposed inconsistent geometry.
- **Measurement judgement:** the benchmark picked a segmenter (0.983 vs 0.85 mask IoU) that failed on real photographs; measuring on 16 real photos showed it engaged on 6, sat at the edge of its own threshold, and claimed about twice the frame, so it was reverted in favour of cross-view consistency.
- **Colour as a measurable problem:** three compounding defects found from a real run's numbers and fixed; palette expanded with candidates scored against the existing set (5 rejected as redundant).
- **Buildability:** brick-proportioned voxels, both orientations, colour-wildcard interiors and a bond-aware running bond.
- **Memory and throughput:** chunked traversal of a 16.7 M-voxel grid with lazy coordinates, early-exit carving, surface-only storage, single-pass distance-transform colour fill, `InstancedMesh` batching, API sub-sampling.
- **Async correctness:** CPU-bound stages run in executors; DB lifecycle via FastAPI lifespan; image responses stream.
- **Degrades rather than collapses:** per-image skipping with reasons, confidence retry, simplification fallback, non-fatal visualization fetches, actionable error strings.

---

## Defects found and fixed through the benchmark

| # | Area | Problem | Fix |
|---|---|---|---|
| 1 | Segmentation | Only the largest mask was kept, so a part reported separately (straw, handle) was amputated | Merge detections whose boxes touch the primary one |
| 2 | Colour | Saturation boosted twice with an unconditional floor lift; no white balance; neutrals matched tinted bricks | Backdrop white balance, single multiplicative gain, neutral-only matching for neutral samples |
| 3 | Reconstruction | Each silhouette cropped to its own box and stretched, so views had different scales | One shared crop window |
| 4 | Reconstruction | Camera basis treated image y as up, carving photos upside-down relative to the tilt | Camera axes match pixel axes |
| 5 | Reconstruction | A skipped photo shifted every later photo to the wrong bearing (up to 171° off with one rejection in 16) | Bearing from upload position (`view_index`) |
| 6 | Reconstruction | The UI's 16-photo two-ring capture was spread around one level circle | Two-ring pose model for even uploads ≥ 12 |
| 7 | Voxelization | `OPEN_ITERS = 0` made SciPy erode the whole grid on every run (silent fallback) | Opening skipped when disabled |
| 8 | Voxelization | Statistical outlier removal stripped real thin parts | Removed |
| 9 | Voxelization | Cubic voxels built models 20% too tall; size depended on framing | Brick-proportioned cells, 28-stud target |
| 10 | LEGO | One footprint orientation; interior colour noise fragmented bricks; identical layers stacked into columns | Both orientations, wildcard interiors, bond-aware staggered layers |
| 11 | Database | `tlsCAFile` always passed, forcing TLS, so the default local MongoDB could not connect | TLS only for TLS URIs |
| 12 | Storage | Full solid hull (~5 M points, 541 MB JSON) stored per run | Surface-only storage |

---

## Known quirks and rough edges

- **CI covers unit tests and the frontend build only;** the accuracy benchmark is run by hand.
- **Real-photo accuracy is unmeasured beyond segmentation.** The 3D, colour and brick figures come from synthetic renders (no lens distortion, cast shadows, motion blur or camera drift).
- **Per-object regressions:** against the original, hull IoU fell by more than 0.02 on 6 of 18 completed objects, sharply on BoomBox (0.70 → 0.23). Lantern still fails (no photo passes segmentation).
- **`elevation_rad`** is returned by `GET /pointcloud` but never written, so it is always null; `image_sizes` is threaded through carving but unused.
- **Stale strings in code:** the `/segment` route docstring still says "backdrop model, YOLO fallback"; the upload heading says "8–16" while the UI accepts 4–16; the backend accepts 1–20.
- **Pipeline runs synchronously inside each request;** no job queue, authentication, rate limiting, per-user scoping or deployment config.
- Reconstruction assumes the turntable model: evenly spaced photos, in order, object turned clockwise seen from above. The other direction yields a mirror image.
- A visual hull cannot recover concavities never seen against the background (inside of a bowl).

