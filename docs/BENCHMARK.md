# Benchmark

How close does a brick model come to the object that was photographed, and can it be built? This compares the first version of Bricked (commit `8863581`) with this one on the same photos, scored by the same code.

## The photos

Nineteen textured 3D models from the [Khronos glTF samples](https://github.com/KhronosGroup/glTF-Sample-Assets), each rendered sixteen times by [`benchmark/photos.py`](../benchmark/photos.py) to look like photos people take: a phone lens, a wooden, cloth or plain table, cast shadows, sensor noise and vignetting. The capture is imperfect on purpose. Turns are uneven by about 5 degrees (one standard deviation), the phone tilts and drifts, the object isn't put back on exactly the same spot, and the light stays with the room while the object turns. The lens is known, and the phone's tilt is given with an error of 1 degree.

Because the objects are known exactly, so is the right answer.

## Results

Both versions build 28 studs long here, which is the only size the first one had.

| | First version | Now |
|---|---|---|
| **Outlines** | | |
| Overlap of the cut-out with the exact outline | 0.664 | 0.985 |
| Photos used, out of 16 | 12.6 | 15.9 |
| **Shape** | | |
| Recovered shape's overlap with the real object (IoU) | 0.425 | 0.804 |
| Objects above 0.6 | 5 | 18 |
| Objects above 0.75 | 1 | 15 |
| **Bricks** | | |
| Finished model's overlap with the real object (IoU) | 0.409 | 0.717 |
| Pieces | 964 | 549 |
| Models in one solid piece | 0 | 19 |
| Separate parts per model | 8.7 | 1.0 |
| Pieces sold in that size and colour since 2020 | 60% | 100% |
| Colour difference from the real object (CIEDE2000) | 24.8 | 16.9 |

Other sizes and styles of this version. All of them came out in one piece.

| | Shape | Finished model | Colour | Pieces | Steps |
|---|---|---|---|---|---|
| Bricks, 20 studs (what the website starts with) | 0.804 | 0.660 | 17.5 | 248 | 43 |
| Bricks, 28 studs | 0.804 | 0.717 | 16.9 | 549 | 63 |
| Bricks, 36 studs | 0.804 | 0.716 | 16.7 | 1070 | 104 |
| With plates, 20 studs | 0.804 | 0.702 | 17.5 | 662 | 82 |
| Bricks, 20 studs, no lens or tilt information at all | 0.807 | 0.668 | 17.7 | 245 | 43 |

**Speed.** On a virtual machine with two CPU cores and no graphics card, run one after the other on the same two objects: 56 seconds per model before, 31 now. Of those, 27 are cutting out sixteen photos, which the website does while the person is still taking them. The other 4 are everything else, from finding the cameras to the finished model.

### Object by object

| Object | Shape before | now | without metadata | Finished model before | now | Parts it fell into before | Colour before | now | Pieces before | now |
|---|---|---|---|---|---|---|---|---|---|---|
| AntiqueCamera | 0.02 | 0.73 | 0.76 | 0.03 | 0.50 | 3 | 26 | 15 | 982 | 149 |
| Avocado | 0.70 | 0.81 | 0.83 | 0.63 | 0.79 | 8 | 23 | 15 | 1276 | 539 |
| BarramundiFish | 0.53 | 0.88 | 0.89 | 0.40 | 0.67 | 5 | 15 | 17 | 294 | 114 |
| BoomBox | 0.05 | 0.92 | 0.93 | 0.11 | 0.85 | 25 | 28 | 19 | 440 | 1099 |
| CesiumMilkTruck | 0.65 | 0.76 | 0.75 | 0.64 | 0.73 | 8 | 32 | 22 | 953 | 710 |
| ChairDamaskPurplegold | 0.31 | 0.76 | 0.77 | 0.35 | 0.70 | 17 | 26 | 17 | 680 | 585 |
| ChronographWatch | 0.20 | 0.42 | 0.43 | 0.21 | 0.24 | 6 | 38 | 32 | 1549 | 677 |
| CommercialRefrigerator | 0.80 | 0.92 | 0.94 | 0.80 | 0.91 | 2 | 17 | 17 | 1166 | 508 |
| DamagedHelmet | 0.70 | 0.80 | 0.79 | 0.67 | 0.76 | 6 | 27 | 22 | 1681 | 1455 |
| Duck | 0.26 | 0.91 | 0.91 | 0.33 | 0.84 | 13 | 25 | 5 | 1411 | 765 |
| Fox | 0.49 | 0.90 | 0.88 | 0.40 | 0.76 | 12 | 22 | 9 | 331 | 125 |
| GlamVelvetSofa | 0.49 | 0.68 | 0.69 | 0.44 | 0.62 | 2 | 19 | 9 | 479 | 255 |
| Lantern | 0.17 | 0.86 | 0.84 | 0.14 | 0.67 | 11 | 18 | 13 | 555 | 65 |
| MaterialsVariantsShoe | 0.34 | 0.65 | 0.65 | 0.34 | 0.60 | 6 | 29 | 18 | 555 | 289 |
| PotOfCoals | 0.65 | 0.91 | 0.92 | 0.65 | 0.89 | 3 | 23 | 20 | 1781 | 1084 |
| SheenChair | 0.20 | 0.76 | 0.77 | 0.23 | 0.63 | 14 | 26 | 14 | 671 | 582 |
| SheenWoodLeatherSofa | 0.56 | 0.82 | 0.80 | 0.51 | 0.81 | 9 | 22 | 13 | 657 | 340 |
| SpecularSilkPouf | 0.38 | 0.83 | 0.84 | 0.38 | 0.76 | 2 | 21 | 19 | 1563 | 665 |
| WaterBottle | 0.56 | 0.96 | 0.96 | 0.54 | 0.88 | 14 | 34 | 26 | 1294 | 426 |

The watch, the shoe and the curved sofa score lowest for the same reason: their real shape is hollow or strongly concave, and outlines can't show that. The 3D scan import can.

## How it is scored

- **Overlap** is the shared volume divided by the combined volume, after scaling both to the same box, on a 64³ grid. It is strict. A shape that is right except for being 5% too tall loses about a tenth. The hollow inside of a brick model counts as filled.
- **One solid piece** counts the groups of pieces joined through studs. More than one means it falls apart when picked up.
- **Colour** compares every visible stud-sized cell with the nearest spots on the real object, using CIEDE2000, where about 2 is just noticeable. A colour in the wrong place counts as wrong. It can't reach zero: photos include the room's light, and there are 45 colours to choose from.

## Real photos

Rendered photos are a stand-in. What has been checked on real ones:

- **The sixteen cup photos in [`TestImageSet`](../TestImageSet)**, taken by hand with an iPhone. All sixteen are used. The outlines miss each other by 6.6 pixels with evenly spaced cameras and by 0.13 after solving, at 384 pixels to the photo's side. The phone had recorded tilts of about 7 and 34 degrees where the first version assumed 17 and 46. There is no exact shape to compare with.
- **[AliceVision's Buddha dataset](https://github.com/alicevision/dataset_buddha)** (CC BY 4.0), 67 photos of a statue on a cluttered table with published camera positions. The cut-outs found the statue in all 67. Starting from cameras that were off by about 5 degrees, solving for sixteen of them brought the outline miss from 10–15 pixels to 0.16–0.51, a little better than the published cameras (0.32–0.80).

## Run it yourself

```bash
pip install pyrender                                     # besides the backend's requirements
PYOPENGL_PLATFORM=egl python benchmark/photos.py models/*.glb --out scenes
cd backend
python ../benchmark/run.py ../scenes --models ../models --size 28 --json ../benchmark/results/v2-28.json
```

`--size`, `--style plates` and `--no-metadata` give the variations, and `--cache folder` keeps the cut-outs between runs. [`run_v1.py`](../benchmark/run_v1.py) scores the first version from a checkout of its commit. The committed results are in [`benchmark/results`](../benchmark/results).
