# Steering

Promptless diffusion feedback for a fulldome. The dome is split into 37 hexagon cells; each cell is its own
image-to-image loop (empty prompt, no CFG) that keeps re-reading its own output. Sound decides which cells move,
how hard, and with which model. Silence leaves the loops to drift on their own.

Research notes, results and the history of every series are in [NOTES.md](NOTES.md) (Traditional Chinese).
Rendered frames and videos are not in the repo: they are written to `out/` and stay local.

## Requirements

- Windows or Linux with an NVIDIA GPU. Developed on an RTX 4090 (24 GB). Running several models at once
  (`form.py`, `pulse.py`) needs about 20 GB of VRAM.
- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- `bash` for the `.sh` scripts (Git Bash on Windows).
- About 40 GB of disk for the model weights, plus room for frames (a 30 s run is 0.2 to 1 GB of JPEGs).

## Setup

```sh
uv sync                      # creates .venv with torch (CUDA 12.8), diffusers and the rest from uv.lock
```

**Model weights.** The scripts run with `HF_HUB_OFFLINE=1`, so they only use weights already in the
Hugging Face cache. Download them once:

```sh
.venv/Scripts/hf download stable-diffusion-v1-5/stable-diffusion-v1-5
.venv/Scripts/hf download sd2-community/stable-diffusion-2-1-base
.venv/Scripts/hf download stabilityai/sd-turbo
.venv/Scripts/hf download stabilityai/sdxl-turbo
.venv/Scripts/hf download stabilityai/stable-diffusion-xl-base-1.0
.venv/Scripts/hf download stabilityai/stable-diffusion-xl-refiner-1.0
.venv/Scripts/hf download madebyollin/sdxl-vae-fp16-fix
.venv/Scripts/hf download Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers
```

Only the models a script uses are needed. The sound-driven versions use the first four.
On Linux, use `.venv/bin/` instead of `.venv/Scripts/`.

**Real-ESRGAN.** Merged blocks are enlarged with Real-ESRGAN x4plus. Put `RealESRGAN_x4plus.pth` (from the
[Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases)) at `out/weights/RealESRGAN_x4plus.pth`.

## Quick start: one sound-driven run

```sh
# 1. a 30 s test track (drone, kick, plucks, ticks, a real silence at 18 to 21 s)
.venv/Scripts/python make_test_audio2.py out/audio/test2.wav

# 2. render frames (version C, about 25 min on a 4090)
.venv/Scripts/python pulse.py out/pulse/test out/audio/test2.wav

# 3. encode a 1920x1920, 60 fps h264 with the sound (last argument = generations per second of the run)
bash encode_sound.sh out/pulse/test out/audio/test2.wav out/share/pulse_test.mp4 12

# 4. still mock-ups of the dome (outside view and seat view) from any frames
.venv/Scripts/python dome_shots.py out/dome_shots/pulse out/pulse/test/0200.jpg out/pulse/test/0285.jpg
```

Any WAV works in place of the test track. Each run also writes `info.json` next to its frames with the
settings, the sections it found and the render time.

## The sound-driven versions

All four read the sound with `listen.py` (three bands: low 20 to 200 Hz, mid 200 to 2500 Hz, high 2500 to
16000 Hz; a level and hits per band; sections and silences) and draw on the 37-cell stage in `stage.py`.

| Script | Idea | Rate | Typical command |
|---|---|---|---|
| `rings.py` (A) | Band = ring: low drives the centre and ring 1, mid ring 2, high the rim. Each hit takes the next cell clockwise. | 12/s | `rings.py out/rings/x song.wav` |
| `form.py` (B) | Form = style: each section brings a new model, spiralling out from the centre. Silence = every cell drifts unsteered. | 6/s | `form.py out/form/x song.wav` |
| `pulse.py` (C) | A and B together, plus light: each ring's brightness follows its band, hit cells flash. Noise after a silence so the next model has material. | 12/s | `pulse.py out/pulse/x song.wav` |
| `bloom.py` | Cells lit one by one by the sound; the style changes when all 37 are lit. | 6/s | `bloom.py out/bloom/x song.wav --gps 6 --rate 4` |
| `sound.py` | First version: loudness = strength, hits = noise. | 6 to 12/s | `sound.py out/sound/x song.wav --model sdturbo --steps 8 --gps 6` |

Useful `pulse.py` options (see `--help`):

- `--light 0.35 0.9`: ring brightness in silence and at full level
- `--flash 0.45`, `--decay 0.4`: how bright a hit cell flashes, and how fast it fades (seconds)
- `--drift 0.45`: how much the cells move in silence
- `--wave 1.5`: seconds for a new style to reach the rim

The model sequence is `STYLES` at the top of `form.py`: `(model, strength, steps)` per section.
Model names: `sd15`, `sd21`, `sdturbo`, `turbo` (SDXL-Turbo), `sdxl`, `refiner`, `sana`.

Use 6 generations per second or fewer for slow models (SD1.5, SD2.1, Refiner); `encode_sound.sh` then fills
the frames in between with cross-fades. At 12 or more there is no blending, which keeps hits sharp.

## Mosaics without sound

```sh
.venv/Scripts/python mosaic.py out/mosaic/x --model sd15 --shape hex --strength 0.6 --steps 55   # random merges
.venv/Scripts/python mosaic.py out/mosaic/x --shape hex --dry                                    # only draw the plan
sh queue.sh         # every line of out/mosaic/runs.txt, squares and hexagons
sh queue_calm.sh    # every line of out/calm/runs.txt, with the slow "calm" plan
```

A `runs.txt` line is `model strength steps`, for example `sd21 0.65 50`. Finished runs are skipped.

## Other scripts

| Script | What it does |
|---|---|
| `feedback.py` | Single whole-dome feedback with SDXL, SDXL-Turbo, Refiner or Sana, up to 5120 px |
| `paper_grid.py` | Repeats the single-image test of the paper's Figure 6 (512 px, 75 iterations) |
| `voronoi.py`, `flock.py`, `hive.py` | Moving Voronoi cells; 5000 bird-shaped cells |
| `upscale.py`, `upscale_run.py` | Real-ESRGAN enlargement of finished frames |
| `dome.py` | Cut a run into a fulldome circle and encode it (up to 5120, h264 or hevc) |
| `dome_preview.html` | Interactive dome viewer in the browser: open it, then load a fisheye mp4 |
| `dome_shots.py` | Still mock-ups (outside and seat view) from fisheye frames, same geometry as the viewer |
| `sheet.py`, `dome_sheet.py`, `compare*.py`, `ladder.py` | Contact sheets and comparisons |
| `bench.py` | Seconds per 512 picture, plain against compiled |
| `make_test_audio.py`, `make_test_audio2.py` | Synthetic test tracks |
| `encode.sh`, `encode_sound.sh` | Frames to h264 mp4, without and with sound |

## Output format

Frames are 1920x1920 fisheye (FullDome): the centre is the zenith, the rim is the horizon, and the bottom of the
image is the front of the dome. The venue (C-LAB FVL DOME) plays HAP at 5120, 6144 or 8192 px.
`dome.py` already writes 5120 masters; the sound-driven versions still stop at 1920.

## Notes

- Content safety: the safety checker is replaced by a pass-through so the loops are not cut off. Check every frame
  of a render before showing it in public.
- `ai-hacking/` is a separate repository (the 2023 AI Hacking seminar code) and is not part of this one.
