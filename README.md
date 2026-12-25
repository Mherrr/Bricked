# Bricked

[![CI](https://github.com/Mherrr/Bricked/actions/workflows/ci.yml/badge.svg)](https://github.com/Mherrr/Bricked/actions/workflows/ci.yml)

**Flick it & brick it.** Photograph something from all sides with your phone and get a LEGO model of it that you can really build: one solid piece, made of parts you can buy, with a parts list and step-by-step instructions.

![Photos, the first version's models, and this version's models side by side](docs/images/before-after.jpg)

*The cup is sixteen real photos. The others are test objects rendered like phone photos. "Before" is the first version of Bricked on the same sixteen photos.*

## What it does

- **Guided camera.** Turn the object on a table, or walk around it and let the phone take the photos by itself. You can also use photos you already have, or a 3D scan.
- **Works out the rest.** It finds the object, recovers where each photo was taken, notices bad photos and says what to fix.
- **Models that hold together.** Every model comes out in one part, in piece and colour combinations LEGO has sold since 2020. Thick parts are hollow, which saves pieces, and it gets a stand if it would tip over.
- **Any size, in seconds.** From 10 to 48 studs, in bricks or with thin plates for finer detail.
- **Instructions.** Follow along in 3D on your phone, or print the PDF. Large overhanging parts are built on their own first, then joined on. Order parts with a BrickLink or Rebrickable file, or open the model in BrickLink Studio.
- **Private by default.** Photos are deleted after 24 hours. A link shares one model, never the photos.

## How good is it?

Nineteen objects, sixteen photos each, the same photos for both versions:

| | First version | Now |
|---|---|---|
| Recovered shape's overlap with the real object (IoU) | 0.42 | **0.80** |
| Finished brick model's overlap, both 28 studs long | 0.41 | **0.72** |
| Pieces it takes | 964 | **549** |
| Models that hold together in one piece | 0 of 19 | **19 of 19** |
| Pieces LEGO has sold in that colour since 2020 | 60% | **100%** |
| Colour difference from the real object (CIEDE2000) | 24.8 | **16.9** |
| Photos to finished model, same computer, two CPU cores | 56 s | **31 s** |

[How this was measured](docs/BENCHMARK.md) · [How it works](docs/HOW_IT_WORKS.md)

## Run it on your computer

You need Python 3.12 and Node 22. There is no database to install and nothing to configure.

```bash
cd frontend
npm install
npm run build

cd ../backend
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn bricked.server.app:app
```

Open http://localhost:8000. The first start downloads the cut-out model (170 MB) and compiles the numeric code, which takes a minute or two.

To work on the website, leave that running and use `npm run dev` in `frontend/`.

**Trying it on your phone.** Phones only allow the camera on HTTPS pages, so `http://192.168…` won't do. A tunnel gives your computer a temporary HTTPS address, for example with [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/): `cloudflared tunnel --url http://localhost:8000`.

## Put it online

On any machine with Docker, about 4 GB of memory and an address that points at it:

```bash
cp .env.example .env                # set the address and a database password
docker compose up -d --build
```

That starts PostgreSQL, the website, a worker and Caddy, which gets the HTTPS certificate by itself. Each extra worker makes one more model at a time and needs about 1.5 GB.

| Setting | Default | |
|---|---|---|
| `DATABASE_URL` | SQLite in `BRICKED_DATA_DIR` | PostgreSQL address |
| `BRICKED_DATA_DIR` | `backend/data` | Where files are kept |
| `BRICKED_INLINE_WORKER` | `1` | Make models inside the web process. Set to `0` when running `python -m bricked.server.worker` |
| `BRICKED_SECURE_COOKIES` | `0` | Set to `1` behind HTTPS |
| `BRICKED_TRUSTED_PROXIES` | `0` | How many proxies in front set `X-Forwarded-For` |
| `BRICKED_BUILDS_PER_DAY` | `30` | Limit per person |
| `BRICKED_PHOTO_HOURS` | `24` | How long photos are kept |
| `BRICKED_GUEST_DAYS` | `30` | How long an unused guest's models are kept |

## Without the website

```bash
cd backend
python -m bricked ../TestImageSet/*.jpg --out cup --size 24 --style plates
python -m bricked scan.glb --out chair
```

This writes the model, a preview, the PDF, an LDraw file and the parts lists to a folder.

## Tests

```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest
cd frontend && npm test
```

The engine tests photograph a made-up object with a made-up camera and check the cameras, the shape, the paint and the finished model. They rebuild every model step by step like a person would, and read the exported files back. The server tests use the API like two different browsers. CI also runs them on Windows and PostgreSQL, and builds the Docker image and makes a model from the sample photos in it.

## Not there yet

- Forgotten passwords can't be reset, because that needs an email service.
- Clear glass, mirrors and fur are hard to cut out, and outlines can't show the inside of a cup. A 3D scan can.
- It has been tried with one real object. The rest of the accuracy figures come from rendered photos.

## Who made it

Bricked began at FullyHacks 2026, where it won Most Technical, as a project by Eli Becker, Mher Sahakyan and Evan Miller. Mher Sahakyan rebuilt it from there. The first version is still in this repository's history at commit `8863581`.

The cut-out model is [IS-Net](https://github.com/xuebinqin/DIS) (Apache-2.0). Part and colour data come from [Rebrickable](https://rebrickable.com/downloads/). Test objects are from the [Khronos glTF sample models](https://github.com/KhronosGroup/glTF-Sample-Assets).

LEGO® is a trademark of the LEGO Group, which does not sponsor, authorise or endorse this project.
