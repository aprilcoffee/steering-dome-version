# Steering

Promptless diffusion feedback for a fulldome, driven by sound. Image models run in loops with an empty prompt,
re-reading their own output; what they drift towards is the residue of their training. The sound steers the
loops: where they show, how fast they change, how hard they are pushed, which model runs, and in what colour.
When the sound stops, nobody steers.

- `steering/`: the engine (layers of feedback loops composited on the dome, in real time order, straight to mp4)
- `scenes/`: one file per piece or experiment; a scene says which layers run and how the sound drives them
- `tools/`: test sounds, contact sheets, dome mock-ups, benchmarks
- `docs/`: [critique](docs/critique.md) of the earlier versions, [experiments](docs/experiments.md) and results
- `legacy/`: the first experiments (December 2026), kept runnable; see [NOTES.md](NOTES.md) (Traditional Chinese)

Rendered videos and frames are not in the repo: they go to `out/`, which stays local.

## Requirements

- An NVIDIA GPU with 12 GB or more (developed on an RTX 4090, 24 GB). Windows or Linux.
- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- About 30 GB of disk for the model weights.

## Setup

```sh
uv sync    # creates .venv with torch (CUDA 12.8), diffusers and the rest, as pinned in uv.lock
```

The code runs with `HF_HUB_OFFLINE=1` and only uses weights already in the Hugging Face cache. Download them once
(only the models your scenes use are needed; the first four plus the two TAESD decoders cover all scenes here):

```sh
.venv/Scripts/hf download stabilityai/sd-turbo
.venv/Scripts/hf download stabilityai/sdxl-turbo
.venv/Scripts/hf download stable-diffusion-v1-5/stable-diffusion-v1-5
.venv/Scripts/hf download sd2-community/stable-diffusion-2-1-base
.venv/Scripts/hf download madebyollin/taesd
.venv/Scripts/hf download madebyollin/taesdxl
.venv/Scripts/hf download madebyollin/sdxl-vae-fp16-fix
```

On Linux use `.venv/bin/` instead of `.venv/Scripts/`. The commands below use the Windows form.

## Quick start

```sh
# test tracks: drone, noise and ambient, 60 s each, with silences (for testing only)
.venv/Scripts/python tools/make_sounds.py audio

# render a scene against a sound: 1920x1920 fisheye, 30 fps, with the sound, about 4 minutes on a 4090
.venv/Scripts/python -m steering.render scenes/emerge.py audio/drone.wav out/exp/emerge_drone

# a quick look: 15 seconds from 40 s in, at half size
.venv/Scripts/python -m steering.render scenes/emerge.py audio/drone.wav out/exp/try --start 40 --seconds 15 --size 960

# contact sheet of one or more runs (one row each, a still every 4 s)
.venv/Scripts/python tools/sheet.py out/exp/sheet.jpg out/exp/emerge_drone out/exp/window_drone

# dome mock-ups (outside view and a seat looking up) from any stills
.venv/Scripts/python tools/dome_shots.py out/shots out/exp/emerge_drone/stills/0044.0.jpg
```

Each render writes `<out>.mp4`, `<out>/stills/` (a still every 2 s) and `<out>/info.json`. The json holds the
scene's full source code, the sound file, the settings, the git commit and the timings, so every run can be
repeated or compared later. Use any WAV or MP3 in place of the test tracks.

## How it works

**Layers.** A scene is a list of layers drawn over black, first to last. A layer is one feedback system:

- `shape="hex"`: 37 hexagon cells (centre, then rings of 6, 12, 18), each its own loop, each picture turned so
  its top faces the rim
- `shape="whole"`: one picture over the whole dome, optionally turning (`spin`)

Each layer has a model, strength and steps, and its own **rate** in generations per second. Between two
generations a cell shows an eased blend of its last two pictures at 30 fps, so a layer at 0.2 generations a
second morphs slowly like weather and one at 8 a second reacts at once. Cells that are invisible do not
generate, so black costs nothing.

**Driving.** Every parameter can be a number or a function of the frame `i`. The sound features (in
`steering/audio.py`, all 0 to 1 per frame) are made for ambient, drone and noise as much as for beats:

| Feature | Meaning |
|---|---|
| `level`, `low`, `mid`, `high` | loudness overall and per band (one shared reference, so the balance shows) |
| `noise` | noisiness: 0 for tones and drones, 1 for noise, filtered or not |
| `bright` | spectral centroid on a log scale |
| `onset` | attacks |
| `silent`, `section` | silences, and a section count that steps at silences and big changes |

`steering/drive.py` has the mappings used by the scenes: `smooth` (attack and release in seconds), `contrast`
(the sound against its own last seconds, so a steady sound reads as calm however loud), `by_ring` (each ring
follows a band), `reveal` (cells appear one by one as a level rises), `sparks` (random cells flare on attacks).

**Masks and colour.** A layer can be seen only through `Blobs` (large soft shapes whose size follows a
function), a `Band` (a soft ring between horizon and zenith), or `Luma` (another layer's brightness, which can
be a hidden layer: one model's shapes become the window onto another model). `grade` sets saturation, exposure,
tint and gamma per frame. `models_by_section` switches a layer's model, with a new seed, at each section.

**Speed.** The loops feed back in latent space (no VAE encode per step) and decode with TAESD for display.
Together that is about 6 times faster than the pixel loop. Measured on an RTX 4090 at 512, batch of 8: SD-Turbo
0.07 s per step, SDXL-Turbo 0.19 s, SD1.5 and SD2.1 about 0.5 s at 12 denoising steps. A 60 s scene renders in
3 to 6 minutes. `tools/bench_models.py` measures your own GPU.

**Strength is a dial between abstract and figurative.** In the latent loop, SD-Turbo at strength 0.6 settles
into stripes and dots; at 0.8 into rooms, maps and flowers. SDXL-Turbo below about 0.6 collapses into smooth
colour fields (useful as a mask), and needs 0.7 to 0.75 for content. SD1.5 and SD2.1 need 10 or more real
denoising steps (steps × strength). See [docs/experiments.md](docs/experiments.md).

## Writing a scene

```python
# scenes/mine.py
from steering.drive import ease, smooth
from steering.dome import Blobs
from steering.layers import Layer

def build(a, dome):                       # a: the sound features, dome: the geometry (dome.ring, dome.n)
    slow = smooth(a, a.level, 2.0, 4.0)   # rises over 2 s, falls over 4 s
    return [
        Layer("ground", shape="whole", model="sd15", strength=0.75, steps=16, warmup=30,
              rate=lambda i: 0.2 + 0.8 * slow[i],          # generations per second
              alpha=lambda i: ease(slow[i], 0.05, 0.5),    # black in silence
              mask=Blobs(size=lambda i: slow[i]),
              grade=lambda i: dict(sat=0.4 + 0.6 * slow[i])),
    ]
```

Models: `sdturbo`, `turbo` (SDXL-Turbo), `sd15`, `sd21`, `sdxl`, `refiner`.

## Notes

- Output is a 1920x1920 fisheye master (centre = zenith, bottom = front). The C-LAB dome plays HAP at 5120 to
  8192 px; upscaling and HAP export are not built yet.
- The safety checker is a pass-through, so the loops are not cut off. Check every frame of a render before
  showing it in public.
- `ai-hacking/` is a separate repository and not part of this one.
