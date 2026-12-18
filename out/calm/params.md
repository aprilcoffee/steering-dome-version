# Calm hexagon runs (2026-12-18)

Command: `sh queue_calm.sh` (reads `out/calm/runs.txt`), which runs
`mosaic.py out/calm/<name> --model M --strength S --steps N --shape hex --plan calm`.

## Shared settings
| | |
|---|---|
| Output | 1920×1920 JPG per generation, circle mask; video `out/dome/calm_<name>_1920.mp4` (h264, 12 pictures/s shown in a 60 fps file, 30 s) |
| Generations | 360 (30 s) |
| Compute size | every block, single or merged, is its own 512×512 feedback |
| Layout | 37 hexagons (384 px high at 1920); merged blocks of 3 or 7 hexagons, enlarged with Real-ESRGAN x4plus when over 1.3× |
| Plan | `calm` (`CALM` in mosaic.py): 0–3 s singles; 3 s a 7-block appears and walks one cell every 18 generations (1.5 s); 8 s a 3-block (walks every 14); 12.5 s a second 7-block (every 20); 17 s the 3-block dissolves, 20 s comes back; 25 s and 29 s the 7-blocks dissolve. At most two 7-blocks and one 3-block at once, never the whole dome |
| Start | soft colour noise (1/32 resolution, bicubic) |
| Prompt | empty, no CFG (guidance 1.0), content filter off (dummy) |
| Seed | 1 |
| Precision / speed | fp16 (SDXL family with madebyollin/sdxl-vae-fp16-fix), channels-last, TF32, torch.compile |

## Runs
| Name | Model (Hugging Face) | Strength | Steps | Effective steps | Single-picture test look (75 iterations) |
|---|---|---|---|---|---|
| sdturbo_s0.8_4steps_hex | stabilityai/sd-turbo | 0.8 | 4 | 3 | patterns → silver objects → posters → world maps; from a photo: interiors |
| sdxl_s0.85_25steps_hex | stabilityai/stable-diffusion-xl-base-1.0 | 0.85 | 25 | 21 | large flat colour blocks and grids, keeps changing |
| sd21_s0.65_50steps_hex | sd2-community/stable-diffusion-2-1-base | 0.65 | 50 | 32 | colour pebbles → figures → street scenes, grey-blue |
| sd15_s0.85_40steps_hex | stable-diffusion-v1-5/stable-diffusion-v1-5 | 0.85 | 40 | 34 | never settles: crowds, rooms, cushions, people in suits, shops |
| refiner_s0.85_40steps_hex | stabilityai/stable-diffusion-xl-refiner-1.0 | 0.85 | 40 | 34 | dark, faces and single objects, cartoon heads |

Single-picture tests: `out/paper_new/sheet_noise.jpg` and `sheet_arch.jpg` (`paper_grid.py`).
Tested but not chosen: sdturbo 0.65/6 (locks into stripes), refiner 0.75/30 (fades to grey), turbo 0.9/6 (birds only, like earlier runs).
Run times are in each `out/calm/<name>/info.json`.

## Run times (RTX 4090)
| Name | Minutes | Video |
|---|---|---|
| sdturbo_s0.8_4steps_hex | 15 | out/dome/calm_sdturbo_s0.8_4steps_hex_1920.mp4 |
| sdxl_s0.85_25steps_hex | 59 | out/dome/calm_sdxl_s0.85_25steps_hex_1920.mp4 |
| sd21_s0.65_50steps_hex | 55 | out/dome/calm_sd21_s0.65_50steps_hex_1920.mp4 |
| sd15_s0.85_40steps_hex | 57 | out/dome/calm_sd15_s0.85_40steps_hex_1920.mp4 |
| refiner_s0.85_40steps_hex | 92 | out/dome/calm_refiner_s0.85_40steps_hex_1920.mp4 |
