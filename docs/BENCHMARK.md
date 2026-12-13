# Bricked — Benchmarks and Results

*Every figure in the headline and results tables comes from the committed result JSON in `benchmark/results/`, measured on `master`. Architecture is in [`BRICKED_OVERVIEW.md`](BRICKED_OVERVIEW.md).*

| Column | What it is | Results files |
|---|---|---|
| **Original** | the FullyHacks code, before any benchmark-driven work | `orig8`, `orig16`, `e2e_orig` |
| **Alternative** | a class-agnostic backdrop segmenter (LAB backdrop fit + GrabCut), built and **reverted**; see Segmenter selection | `new8`, `new16`, `e2e_new` |
| **Current** | what ships on `master` (YOLO11x-seg with merged detections, 80% vote carving, backdrop white balance, 52-colour palette) | `current8`, `current16`, `e2e_current` |

**Only the Original and Current columns describe real states of the shipped pipeline. Never quote an Alternative figure as a result** (0.983 mask IoU, 100% of photos, 0.689 hull IoU, 8.7 s, 6.3 MB, 86×, 0.20 s, 69% bonded, 3.97 studs per brick are all Alternative).

---

## Headline numbers

Current vs Original, 8-photo captures, 19 objects with ground truth:

| Metric | Original | Current | Change |
|---|---|---|---|
| Brick-colour error ΔE (visible surface) | 20.2 | **12.8** | **−37%** |
| 3D reconstruction IoU, carved hull (mean) | 0.398 | 0.491 | **+23%** |
| 3D reconstruction IoU, carved hull (median) | 0.345 | 0.566 | +64% |
| 3D IoU of final voxel model | 0.374 | 0.458 | +22% |
| Objects above 0.6 hull IoU (of 19) | 3 | 7 | 2.3× |
| Objects above 0.5 hull IoU (of 19) | 6 | 12 | 2× |
| Photos passing segmentation | 72% | 76% | +4 pts |
| Segmentation mask IoU (passing photos) | 0.779 | 0.854 | +10% |
| Upload → finished model, via API | 72.6 s | 9.3 s | **7.8× faster** |
| Slowest run, via API | 139.6 s | 14.5 s | 9.6× faster |
| Pipeline compute per model | 43.2 s | 9.4 s | 4.6× faster |
| Voxelization stage | 22.2 s | 0.32 s | **69× faster** |
| Reconstruction stage | 11.1 s | 3.4 s | 3.3× faster |
| Point cloud stored per run | 541 MB | 7.5 MB | **72× smaller** |
| Points stored per run | 5.03 M | 107 k | 47× fewer |
| `GET /pointcloud` latency | 10.5 s | 0.15 s | **70× faster** |
| `GET /model` payload | 318 kB | 121 kB | 2.6× smaller |
| Bricks per model (mean) | 2,861 | 1,075 | 2.7× fewer |
| Studs per brick | 3.12 | 4.16 | +33% |
| Bricks bonded to ≥ 2 bricks below | 38% | 75% | +37 pts |
| LEGO palette | 19 colours | 52 colours | +174% |
| Neutral lightness levels | 4 | 7 | +75% |
| Captures reconstructed | 18 / 19 | 18 / 19 | same (Lantern fails both) |

**Read these two rows carefully:**
- **Colour error is quantization error,** not accuracy against the true object colour. `evaluate.py` computes the mean CIE76 ΔE between each visible voxel's *sampled* colour and the colour of the brick covering it. It measures how faithfully the brick palette reproduces the reconstructed surface colour; the white-balance and saturation fixes changed the sampled colours themselves, which this metric cannot score against ground truth.
- **Latency ratios are likely cross-machine.** The methodology names a 4-core Linux cloud VM, and the Original/Alternative captures were rendered with OSMesa (Linux only). The Current results were produced right after commit `eaf9917` made the renderer run on Windows, and `t_upload` jumps from 0.024 s to 0.13 s, which points to a different host. The commit history does not record which machine produced each column. The storage, payload, point-count and stage-structure changes (e.g. voxelization no longer processes 5 M points) are machine-independent; treat the time ratios as order-of-magnitude.

---

## Method

- **Dataset:** 19 textured models from the Khronos glTF Sample Assets: AntiqueCamera, Avocado, BarramundiFish, BoomBox, CesiumMilkTruck, ChairDamaskPurplegold, ChronographWatch, CommercialRefrigerator, DamagedHelmet, Duck, Fox, GlamVelvetSofa, Lantern, MaterialsVariantsShoe, PotOfCoals, SheenChair, SheenWoodLeatherSofa, SpecularSilkPouf, WaterBottle (ToyCar excluded: its cloth cannot be solid-filled into reliable ground truth).
- **Captures:** rendered with pyrender as turntable photos matching the backend's camera model: 960×720 JPEG, studio backdrop with a lighting gradient, vignette, random per-shot tint and Gaussian noise. **8 photos** (one ring, 152 total) and **16 photos** (8 level + 8 from 45° above, 304 total).
- **Ground truth:** per-photo foreground masks from the depth buffer, and a 64³ solid occupancy grid per model (surface rasterized, closed, floor-sealed, flood-filled).
- **Metrics:** segmentation pass rate and mask IoU (over photos that pass); 3D IoU with prediction and ground truth each normalized to their bounding box on a 64³ grid (hull filled before scoring; voxels scaled to 1.2:1); studs per brick = voxels ÷ bricks; bonded share = of bricks resting on something, the share spanning ≥ 2 distinct bricks below; largest connected build; colour error as defined above; single-process CPU wall-clock, no GPU.
- **Harnesses:** `evaluate.py` calls the backend's stage functions directly; `e2e_api.py` drives a live FastAPI + local MongoDB/GridFS server over HTTP.

---

## Results — 8-photo capture (19 objects, mean)

| Metric | Original | Alternative (reverted) | Current |
|---|---|---|---|
| Captures reconstructed | 18 / 19 | 19 / 19 | 18 / 19 |
| Photos segmented | 72% | 100% | 76% |
| Segmentation mask IoU | 0.779 | 0.983 | 0.854 |
| 3D IoU, carved hull (mean) | 0.398 | 0.689 | 0.491 |
| 3D IoU, carved hull (median) | 0.345 | 0.689 | 0.566 |
| 3D IoU, final voxel model | 0.374 | 0.616 | 0.458 |
| Voxels per model | 8,334 | 3,930 | 4,701 |
| Bricks per model | 2,861 | 934 | 1,075 |
| Studs per brick | 3.12 | 3.97 | 4.16 |
| Bricks bonded to ≥ 2 below | 38% | 69% | 75% |
| Bricks in largest connected build | 98.5% | 96.9% | 98.1% |
| LEGO colours used | 4.1 | 5.4 | 5.3 |
| Colour error ΔE (visible voxels) | 20.2 | 17.2 | 12.8 |
| Segmentation time | 9.67 s | 4.86 s | 5.63 s |
| Reconstruction time | 11.08 s | 3.89 s | 3.36 s |
| Voxelization time | 22.21 s | 0.31 s | 0.32 s |
| Brick packing time | 0.25 s | 0.07 s | 0.07 s |
| Pipeline compute time | 43.22 s | 9.13 s | 9.37 s |

Brick counts are not strictly comparable with the Original, whose grid size depended on photo framing; both later versions fix it at 28 studs, so studs per brick is the fairer packing measure. The Alternative's segmentation and 3D rows reflect the synthetic-capture bias quantified under Segmenter selection.

## Results — 16-photo two-ring capture (19 objects, mean)

| Metric | Original | Alternative (reverted) | Current |
|---|---|---|---|
| Captures reconstructed | 19 / 19 | 19 / 19 | 19 / 19 |
| Photos segmented | 72% | 100% | 77% |
| Segmentation mask IoU | 0.827 | 0.983 | 0.842 |
| 3D IoU, carved hull (mean) | 0.353 | 0.683 | 0.484 |
| 3D IoU, carved hull (median) | 0.295 | 0.687 | 0.602 |
| 3D IoU, final voxel model | 0.336 | 0.615 | 0.451 |
| Bricks per model | 2,649 | 918 | 1,057 |
| Studs per brick | 2.95 | 4.09 | 4.23 |
| Bricks bonded to ≥ 2 below | 36% | 70% | 75% |
| Bricks in largest connected build | 96.9% | 97.5% | 98.9% |
| LEGO colours used | 4.2 | 5.2 | 5.2 |
| Colour error ΔE (visible voxels) | 19.5 | 17.0 | 13.2 |
| Pipeline compute time | 56.10 s | 14.91 s | 17.22 s |

On this synthetic set every object is fully visible from one ring, so the second ring costs compute for no IoU gain; the benchmark cannot reward the vertical constraint it supplies on real captures.

## Results — end-to-end through the HTTP API (8 photos, 19 runs, mean)

| Metric | Original | Alternative (reverted) | Current |
|---|---|---|---|
| Runs completed | 18 / 19 | 19 / 19 | 18 / 19 |
| `POST /segment` | 9.4 s | 4.0 s | 5.2 s |
| `POST /reconstruct` | 32.6 s | 4.3 s | 3.6 s |
| `POST /voxelize` | 30.30 s | 0.33 s | 0.37 s |
| `POST /lego` | 0.29 s | 0.09 s | 0.07 s |
| Upload → finished model | 72.6 s | 8.7 s | 9.3 s |
| Point cloud in GridFS | 541.0 MB | 6.3 MB | 7.5 MB |
| Points stored per run | 5,031,739 | 89,974 | 107,026 |
| `GET /pointcloud` | 10.55 s | 0.20 s | 0.15 s |
| `GET /model` payload | 317,693 B | 102,614 B | 120,650 B |
| Bricks per model | 2,869 | 936 | 1,071 |

The API-level reconstruction and voxelization speedups exceed the direct-call ones because the Original also serialized and re-parsed a ~541 MB JSON point cloud through GridFS between those stages.

## Per-object results (8 photos, Original → Current)

| Object | Photos segmented | Hull IoU | Bricks | API time, s |
|---|---|---|---|---|
| AntiqueCamera | 50% → 25% | 0.04 → 0.05 | 6,541 → 1,882 | 139.6 → 14.5 |
| Avocado | 88% → 100% | 0.59 → 0.79 | 1,292 → 1,118 | 39.9 → 8.6 |
| BarramundiFish | 100% → 100% | 0.19 → 0.62 | 1,170 → 306 | 34.5 → 7.3 |
| BoomBox | 62% → 88% | 0.70 → 0.23 | 5,298 → 737 | 135.6 → 10.1 |
| CesiumMilkTruck | 75% → 100% | 0.37 → 0.72 | 4,515 → 1,035 | 100.0 → 10.0 |
| ChairDamaskPurplegold | 88% → 100% | 0.31 → 0.22 | 2,445 → 493 | 57.5 → 7.9 |
| ChronographWatch | 50% → 62% | 0.23 → 0.22 | 4,396 → 1,167 | 95.7 → 11.1 |
| CommercialRefrigerator | 38% → 62% | 0.59 → 0.60 | 2,256 → 2,178 | 50.5 → 9.1 |
| DamagedHelmet | 62% → 62% | 0.49 → 0.60 | 5,455 → 1,969 | 114.7 → 11.1 |
| Duck | 100% → 100% | 0.67 → 0.65 | 2,137 → 1,330 | 79.5 → 10.0 |
| Fox | 50% → 100% | 0.14 → 0.67 | 1,326 → 318 | 31.4 → 6.7 |
| GlamVelvetSofa | 75% → 88% | 0.27 → 0.51 | 1,290 → 568 | 42.2 → 8.5 |
| Lantern | 12% → 0% | failed → failed | failed → failed | failed → failed |
| MaterialsVariantsShoe | 38% → 38% | 0.17 → 0.37 | 1,275 → 546 | 31.0 → 7.5 |
| PotOfCoals | 100% → 100% | 0.70 → 0.68 | 4,253 → 1,693 | 120.0 → 10.6 |
| SheenChair | 100% → 62% | 0.32 → 0.24 | 2,589 → 527 | 51.9 → 7.9 |
| SheenWoodLeatherSofa | 88% → 100% | 0.30 → 0.60 | 1,590 → 708 | 59.2 → 8.9 |
| SpecularSilkPouf | 100% → 62% | 0.60 → 0.53 | 1,885 → 1,332 | 71.6 → 10.6 |
| WaterBottle | 100% → 100% | 0.47 → 0.53 | 1,786 → 1,449 | 51.9 → 7.4 |

Of the 18 objects both versions reconstruct, hull IoU rose by more than 0.02 on 9 (largest: Fox +0.53, BarramundiFish +0.43, CesiumMilkTruck +0.35), was within ±0.02 on 3, and fell by more than 0.02 on 6 (BoomBox 0.70 → 0.23, SheenChair, ChairDamaskPurplegold, SpecularSilkPouf, and small drops on Duck and PotOfCoals). Lantern fails in both: no photo passes segmentation. These are COCO-trained-detector failures on non-COCO renders as much as reconstruction effects; the segmentation column shows which.

---

<a id="segmenter-selection"></a>
## Segmenter selection (why the 0.983 candidate was reverted)

On the synthetic captures, the class-agnostic backdrop segmenter scored far higher than the detector (measured 2026-09-24, 160 photos):

| Segmenter | Mask IoU | Photos with no detection |
|---|---|---|
| YOLO11x-seg + CLAHE/unsharp | 0.559 | 41 / 160 |
| YOLO11x-seg, full-res masks | 0.560 | 41 / 160 |
| YOLO11x-seg, no pre-processing | 0.600 | 38 / 160 |
| Backdrop model + GrabCut | 0.983 | 0 / 160 |

(These are early, pre-merge YOLO configurations; the shipped detector with touching-mask merging scores 0.854 on passing photos.)

The result did not transfer. On 16 real photographs of one object on a domestic backdrop (`TestImageSet/`):

| | Synthetic captures | Real photographs |
|---|---|---|
| Photos the backdrop model accepted | 160 / 160 (100%) | **6 / 16 (38%)** |
| Border residual vs the 4.0 cutoff | well clear | **3.42–4.00, every one marginal** |
| Mean mask area where it engaged | matches ground truth | **21.6% of frame** |
| Mean mask area from the detector | — | **11.3% of frame** |

A rendered studio backdrop is a smooth quadratic with no cast shadow, so the model fits it exactly. A real backdrop is not: the fit lands at the edge of its own threshold, and where it engages it claims about twice the frame (the cast shadow read as foreground).

Visual-hull carving intersects silhouettes across views, so it depends on **cross-view consistency** more than per-image accuracy. Mixing two segmenters that disagree by 2× on a threshold that flips between shots also corrupts the shared crop window:

| Mask area across 16 views of one object | Range | Std dev |
|---|---|---|
| Mixed backdrop/detector segmentation | 12.9 pts | 5.0 |
| **Single segmenter (shipped)** | **1.5 pts** | **0.4** |

**12× more consistent view to view**, which is the property the carver consumes. The shipped pipeline uses YOLO11x-seg on every frame with touching detections merged.

*Provenance:* the 16 photos are committed; the real-photo numbers above are recorded here and in commit `334eff0`, but no script or result JSON for this measurement is committed, so it cannot be re-run from the repo as-is.

---

## Tuning history (measured 2026-09-24 on intermediate code)

These ablations drove the design but were measured before later changes (the vote threshold has since moved from 100% to 80%, and the packer ablations ran on voxels from the reverted segmenter). Use them to explain decisions, not as current figures.

**Silhouette normalization × camera convention** (perfect masks, 128³ grid, mean hull IoU):

| Normalization | Old camera axes | Corrected axes |
|---|---|---|
| Per-view crop (original) | 0.424 | 0.480 |
| Shared scale, per-view centre | 0.463 | 0.506 |
| Shared crop window (chosen) | 0.440 | 0.530 |

**Carving rule** (perfect masks, shared crop, corrected axes, mean hull IoU):

| Thin-part opening | Vote threshold | Dilation | Mean IoU |
|---|---|---|---|
| 3 px (original) | 75% | 2 px | 0.530 |
| 3 px | 100% | 2 px | 0.634 |
| 0 px | 75% | 2 px | 0.540 |
| 0 px | 100% | 2 px | 0.673–0.676 |
| 0 px | 100% | 0 px | 0.642 |

The shipped rule is 0 px opening, **80%** vote, 2 px dilation, plus a 2-view concavity veto. On the analytic elongated-box unit test, 80% scores 0.758 IoU versus 0.842 at 100%; the trade was made to tolerate camera-model error on real captures, and it has not been re-measured on the synthetic set at 100% since.

**Voxel stage:** without statistical outlier removal voxel IoU 0.587 → 0.616 (outlier removal stripped thin parts); Gaussian σ 0.2 → 0.5 / 0.8 left IoU flat (0.604 / 0.604 / 0.596); k-means 6 → 8 / 10 colours lowered ΔE 17.05 → 16.65 / 16.33 at the cost of more bricks (1,207 → 1,245 / 1,270).

**Brick packer** (same voxels, 19 objects):

| Packer | Bricks | Studs per brick | Bonded to ≥ 2 below |
|---|---|---|---|
| Both orientations, alternating layers, colour-strict | 1,211 | 2.85 | 49.0% |
| + bond weight 3.0, colour-strict | 1,211 | 2.85 | 51.3% |
| + interior cells as colour wildcards, bond weight 0 | 848 | 3.96 | 63.6% |
| + wildcards and bond weight 3.0 (chosen) | 851 | 3.96 | 67.9% |

Interior wildcards alone removed 30% of bricks.

**Palette expansion (commit `7552be0`):** 36 → 52 colours; candidates scored against the existing palette, 5 rejected as perceptually redundant; the neutral ramp went from 4 lightness levels to 7 (largest gap 104 → 81 L units). Mean LAB quantization error fell 12.3% over random colours and 25.7% over a grey ramp. (The 19 → 36 step came on 2026-09-24.)

---

## Performance engineering (current code)

- **Early-exit carving:** each view projects only voxels still in the running, so most of the 16.7 M-voxel grid is gone after a view or two. Reconstruction 11.1 s → 3.4 s.
- **Surface-only storage:** only the hull shell is serialized and the voxel stage refills it. 5.03 M → 107 k points, 541 MB → 7.5 MB per run, `GET /pointcloud` 10.5 s → 0.15 s.
- **Voxelization 69× faster** (22.2 s → 0.32 s): a far smaller input cloud, no outlier removal over millions of points, and one distance-transform colour fill in place of per-voxel neighbour search.
- **Segmentation 1.7× faster** (9.7 s → 5.6 s per 8 photos), within the cross-machine caveat above.

---

## Summary of results (current figures only)

**Measurement and evaluation**
- Built a ground-truth benchmark (19 glTF assets, headless turntable rendering, 64³ solid ground truth, per-photo masks, HTTP harness) and kept or rejected changes on measured IoU, brick structure, colour error and latency.
- Caught a benchmark-validity failure: a segmenter scoring 0.983 mask IoU on synthetic captures engaged on only 6 of 16 real photographs (38%) and claimed about 2× the frame where it did; reverted it and chose the detector for cross-view consistency (mask-area spread across 16 views cut 12×, std dev 5.0 → 0.4).

**Project scope**
- Full-stack photo-to-LEGO pipeline (FastAPI, MongoDB/GridFS, Motor, OpenCV, Open3D, SciPy, Ultralytics YOLO11, React 19, Vite, Tailwind, Three.js) turning 4–16 photos into a buildable brick model and parts list.
- Visual-hull reconstruction over a 256³ (16.7 M-voxel) grid from first principles in NumPy (camera model, projection, analytic focal length, chunked early-exit carving) with no calibration step.
- Five-stage async pipeline over a MongoDB state machine (409 on out-of-order stages, per-stage timestamps, failure capture) with GridFS for every binary or bulk artifact.
- Three Three.js viewers using `InstancedMesh`, so a model renders in one draw call, with leak-free WebGL teardown.

**Accuracy**
- Hull IoU +23% (0.398 → 0.491 mean, median 0.345 → 0.566); objects above 0.5 IoU 6 → 12, above 0.6 3 → 7.
- Brick-colour quantization error −37% (ΔE 20.2 → 12.8) after diagnosing three compounding defects from a real run's voxel data (R−B of +65 on a neutral shoe): a doubled saturation boost with a floor lift, no white balance, and nearest-colour search weighting lightness equally with chroma (neutral grey matched Dark Tan over Dark Stone Gray).
- White balance estimated from the backdrop, after recognising that an object-based estimate neutralises a monochrome object.
- Palette 19 → 52 real colours; neutral ramp 4 → 7 levels; grey-ramp quantization error −25.7%.
- Fixed silhouette-scale, camera-axis and view-bearing bugs and added two-ring capture support (16-photo hull IoU 0.353 → 0.484).
- Merged touching YOLO detections so parts reported separately survive (mask IoU 0.779 → 0.854 on passing photos, photos passing 72% → 76%).

**Performance**
- Upload → model 72.6 s → 9.3 s (7.8×), worst case 139.6 s → 14.5 s (9.6×), on CPU (time ratios likely cross-machine; see caveat).
- Per-run storage 541 MB → 7.5 MB (72×); `GET /pointcloud` 10.5 s → 0.15 s (70×).
- Voxelization 22.2 s → 0.32 s (69×); reconstruction 11.1 s → 3.4 s (3.3×).

**Buildability**
- Rewrote the packer (both orientations, colour-wildcard interiors, bond-aware staggered layers): studs per brick 3.12 → 4.16 (+33%), bonded bricks 38% → 75%.
- Brick-proportioned (1.2:1) voxels at a fixed 28-stud span.

**Quality and tooling**
- Found and fixed 12 defects through the benchmark (listed in [`BRICKED_OVERVIEW.md`](BRICKED_OVERVIEW.md#defects-found-and-fixed-through-the-benchmark)).
- 15 unit tests covering carving, detection merging, the quality gate, white balance, colour matching, voxelization and packing, all passing in GitHub Actions CI on every push.
- Fixed a MongoDB TLS bug that blocked every local-database deployment.

---

## Scope of measurement

- **Against exact ground truth (synthetic):** hull and voxel IoU, brick counts, studs per brick, bonding, connectivity, per-stage latency, payload and storage size, colour quantization error.
- **On real photographs:** only the segmenter decision (16 photos of one object). 3D accuracy on real captures is unmeasured.
- **Not modelled by the renderer:** lens distortion, cast shadows, motion blur, camera drift.
- **Machine:** see the latency caveat under Headline numbers.
