# How Bricked works

A phone sends photos. The server cuts the object out of each one, works out where the camera was, carves a solid from the outlines, paints it, and rebuilds it from LEGO pieces that can be bought and put together in order. This page follows one object through the code and says why each step is done the way it is. Numbers come from [the benchmark](BENCHMARK.md).

```
photos ─ cut out ─ find the cameras ─ carve ─ paint ─┐
                                                     ├─ shape ─ cells ─ bricks ─ steps ─ model, PDF, parts lists
3D scan (GLB, OBJ, PLY, STL) ────────────────────────┘
```

A *shape* is a grid of about 160 voxels to its longest side with a colour on every surface voxel. Everything after it is independent of where it came from, takes a second or two, and is repeated for each size a person tries.

## 1. Reading photos: `engine/photos.py`

Photos carry more than pixels. The lens gives the focal length, including for cropped photos, by rebuilding the full 4:3 frame the crop came from. iPhones also store their accelerometer reading in Apple's private metadata block, which gives the camera's tilt and roll to about a degree. Display P3 photos are converted to sRGB. What is stored afterwards is a fresh copy without any metadata, so no location is kept.

The browser shrinks photos before sending them, which would throw the metadata away, so it sends that block separately. iPhone originals (HEIC) are small already and go as they are.

## 2. Cutting out the object: `engine/cutout.py`

[IS-Net](https://github.com/xuebinqin/DIS) (Apache-2.0) marks the most prominent object in a picture without needing to know what it is. It runs on the CPU through ONNX Runtime. Two changes make it practical on a small server: running at 768 instead of 1024 pixels is 1.8 times faster and costs 0.001 in overlap, and turning off memory preallocation brings the peak from 1.6 GB to 1.0 GB.

One photo can't tell a lamp whose chain was too thin to see from a coin lying nearby. Such loose bits are marked "maybe". They never contradict another photo, and they become part of the model only if at least a quarter of the photos that see them clearly show them attached.

## 3. Finding the cameras: `engine/calibrate.py`, `engine/solve.py`

Carving needs to know where every photo was taken from. Nobody turns an object by exactly 45 degrees, and an error of a few degrees is enough to carve the legs off a chair.

Usual photogrammetry matches surface texture between photos. That fails here: photos are 45 degrees apart and many objects are plain. Outlines work instead. The line of sight through a point on one photo's outline just grazes the object, so somewhere along it there must be a point that lies inside the outline in all the other photos. If the cameras are wrong there is no such point, and the best candidate misses another outline by some number of pixels.

That miss is the error to minimise. It is measured with signed distance images, so it is smooth, and it stays informative for thin parts that a wrongly posed carving has already lost. Levenberg–Marquardt solves for six numbers per photo, an offset per lap and the focal length. What is known in advance (tilt from the phone, roughly even turns, a phone that stayed put) enters as a prior with a spread. A robust loss keeps one bad outline from dragging the rest.

- **Which way was it turned?** Both directions are solved and the better fit wins. Turned the wrong way, the sample cup fits 12 times worse. If both fit equally well the object is round and it doesn't matter.
- **Bad photos.** When the photos disagree, each of the three most suspicious is left out in turn, and stays out if that cuts the disagreement by a third.
- **Nonsense.** If the outlines still miss by more than 1.2% of the object's size, the photos are refused with advice. Shuffled photos end up near 2%; good sets are under 0.5%.

A solve takes about 1.5 seconds. On the benchmark it gives the same shapes as knowing the cameras exactly.

## 4. Carving: `engine/carve.py`

A voxel stays if it falls inside every outline, with 1.5 pixels of slack. Then:

- **Straightening.** The object is turned about its vertical axis until its footprint has the tightest bounding box. Bricks only come in right angles, and a slightly crooked box would get jagged sides.
- **The floor.** No photo sees the underside, so carving leaves a hidden cone below it. Slicing the model with a rising plane costs nothing while it only removes cone, because the front of the base still explains every outline. The first slice that would leave outline unexplained is the floor. Finding this was worth more than anything else after the cameras: the duck goes from 0.75 to 0.91.
- **Ghosts.** Places that happen to fall inside every outline but were never there always hide behind the real object, so loose pieces that no photo needs are dropped.

## 5. Painting: `engine/colour.py`

Each surface voxel is looked up in the photos that see it, weighted by how squarely they face it. Phones pick a new exposure for every shot, so per-photo brightness offsets are solved first by making shared spots agree. Highlights only ever add light, so the blend starts from the middle value by lightness and drops what disagrees with it. Finally shading is removed: how lightness varies with surface direction is fitted within groups of similar hue, so an underside gets the colour it would have in the light, and a white belly isn't mistaken for a bright spot.

## 6. Cells and colours: `engine/cells.py`

The shape is resampled into cells of one stud by one brick, or one plate. Simply asking "is this cell half full?" loses chair legs and cup walls, so sheets and thin parts get their own rules. A leaning straw can cross from one stud to the next without filling either, so parts that come apart are linked again through the cells that hold the most material between them. The grid may stretch by up to 4% and slide to make flat faces land between bricks instead of halfway through a row.

There are 45 colours to choose from: the ones LEGO has put in at least two sets since 2020 as a 1×1 brick or plate. A small set is chosen for the whole model by adding the colour that helps most until another wouldn't be noticed, then reconsidering each choice. Differences are measured with CIEDE2000. Two rules keep it from looking noisy or dull:

- **Specks.** A colour hardly different from one already chosen counts for less, and a cell that could be either goes to the more common colour. Warm light on a yellow duck doesn't leave orange specks.
- **Eyes.** An eye that falls across two bricks would be outvoted in both. So a small spot that clearly stands out claims the cell that holds the most of it, or as many cells as it would fill.

Last, thick parts are hollowed out, as brick sculptors do, because nobody can see the middle and it has to be bought too. Walls, floor and roof stay two studs thick, or three on large models. The roof of the hole steps inwards by one stud a layer, so every piece of it rests on the one below. This saves an eighth of the pieces at 20 studs, averaged over the benchmark, and half on a large, chunky model.

## 7. Bricks: `engine/bricks.py`

Pieces are placed greedily, then improved by simulated annealing: lift out a few neighbouring pieces, fill the gap again, keep the change if it uses fewer pieces, locks more neighbours together or leaves less hanging in the air. Hidden cells may take any colour. A size and colour combination is only used if LEGO has made it recently.

Then the model is made to hold together. While it is in several parts, the smallest is joined by, in order of preference: one piece across a gap; the same with one cell repainted; a small strap underneath; or a filled corner that gives a piece room to cross.

## 8. Balance and steps: `engine/model.py`, `engine/steps.py`

If the centre of mass is too close to the edge of the footprint, the model gets the smallest single plate that lets it lean 12 degrees.

Pieces are ordered layer by layer, so nothing is ever in the way of the next one. A piece with nothing beneath it waits for the first one that can hold it from above. If one to three pieces are waiting there, they are clipped under that piece before it goes on, so a chair seat grows outwards from its legs. If it is more, like the lamp on a lantern, they become a section: built first, on its own and by the same rules, then joined on. Sections can contain sections. In LDraw files they are submodels.

The tests replay every step and fail if a piece would have nothing to hold on to, would have to pass through another, or is built and never joined.

## 9. Pictures and files: `engine/render.py`, `booklet.py`, `export.py`

A small ray caster draws the instruction steps, with studs, edge lines and an outline around new pieces, in about 0.1 seconds each and without a graphics card. Exports are LDraw (for BrickLink Studio), a BrickLink wanted list, a Rebrickable list, a spreadsheet and the PDF booklet. Colour and part numbers come from Rebrickable's catalogue; `tools/build_parts_table.py` rebuilds the table.

## 10. 3D scans: `engine/scan.py`

Outlines can't show a hollow, but a scan can. Scans are rarely closed: the underside is missing and dark spots leave holes. The inside is found as the function whose slope best matches the surface normals (Poisson reconstruction), solved with a Fourier transform in about a second. A duck with its underside and six patches missing keeps 0.95 overlap.

## The server: `backend/bricked/server`

- **FastAPI** with **PostgreSQL**. With no configuration it uses SQLite and runs jobs inside the web process, so one command is enough on a laptop.
- **Queue.** Jobs are rows. A worker claims one with `SELECT … FOR UPDATE SKIP LOCKED` and holds a lease that it renews. If it dies, the lease runs out and the job is retried, three times at most. Each photo is cut out as it arrives, so most of the work is done by the time the last one is taken.
- **People.** Everyone starts as a guest with a session cookie. Signing up adds an email and a password (scrypt) to the same user, so nothing has to be moved. Builds are private; sharing makes a link to one model and never to photos.
- **Limits.** Counters live in the database and hold across processes. Requests from other sites are refused by checking `Origin`.
- **Clean-up.** Photos and cut-outs are deleted after 24 hours, guests who haven't been back for 30 days with everything they made.

## The website: `frontend/src`

TypeScript, React and Three.js, designed for a phone first. The camera screen counts photos as the sixteen studs of a 2×8 brick. In "turn it" mode it shows the last photo faintly, to judge the next turn by. In "walk around it" mode it reads the phone's motion sensors and takes the photo itself at each mark. Without sensors it falls back to the shutter button.

## Tried and left out

- **Depth from a single photo** (Depth Anything V2 Small), to recover hollows. At best it gained 0.003 overlap on average; at normal settings it damaged chairs, foxes and ducks.
- **A printed marker sheet**, and **AR tracking.** Outlines alone already match exact cameras, so both would add work for the person and nothing to the result.
- **Wi-Fi sensing** can tell that someone is in a room; it is far too coarse for the shape of a cup.
- **Generative image-to-3D models** need a graphics card and invent the sides they can't see. The scan import accepts their GLB files, so one can be plugged in later.
