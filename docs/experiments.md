# Experiments (December 2026)

Each scene in `scenes/` was rendered against the three test tracks from `tools/make_sounds.py` (drone, noise,
ambient; 60 s each, with silences). The test sounds are placeholders for checking how the image responds,
not proposals for the piece's sound. Contact sheet: `tools/sheet.py`.

## Findings about the models in the latent loop

Measured with 4 random-colour starts, 80 to 100 generations each (`out/exp/cell_variants.jpg`,
`out/exp/turbo_variants.jpg`).

| Model | Setting | Where it settles |
|---|---|---|
| SD-Turbo | strength 0.6, 4 steps | stripes, dashes, dot grids (graphic, abstract) |
| SD-Turbo | strength 0.8, 4 steps | rooms, maps, flowers, wood (figurative) |
| SD-Turbo | VAE round trip every 1 or 4 generations | no visible difference; 2 to 4 times slower |
| SDXL-Turbo | strength 0.55 to 0.9, 4 or 8 steps | collapses to flat yellow-green fields |
| SDXL-Turbo | strength 0.75 + latent noise 0.15 per generation | stays figurative (birds on branches) |
| SD1.5, SD2.1 | strength 0.7, 16 to 20 steps (DDIM) | landscapes, skies, objects, people |

So strength is a usable dial from abstract to figurative, and the fast latent path costs nothing visually.
SDXL-Turbo needs a noise floor; without one it is still useful as a smooth mask source.

Speed per generation, batch of 4 cells at 512, RTX 4090 (while another render shared the GPU, so roughly
half speed): SD-Turbo 0.31 s at strength 0.6, 0.52 s at 0.8; SDXL-Turbo 0.19 to 0.38 s alone.

## Scenes

| Scene | Idea | Drone | Noise | Ambient |
|---|---|---|---|---|
| `emerge` | slow SD2.1 world in soft blobs + fast SD-Turbo cells per ring | works: black start, grows, the world takes over in the swell, black in the silence, returns | cells dominate, rings of cells around a dark centre; reads as busy | full dome most of the time (steady sound) |
| `window` | hidden model as soft mask onto another | first version: SD-Turbo mask gave confetti dashes | | |
| `tides` | three speeds, colour as main response | warm, slow morph, birds at the end; outer ring flat | grey, bleached, floral, garden | cool grey |
| `horizon` | brightness moves a ring between horizon and zenith | flat yellow (SDXL collapse) | | |

Changes after the first round:

- Foreground layers follow `contrast` (the sound against its last 8 s) instead of absolute level, so a steady
  loud sound reads as calm and only change opens cells. Cell strength rises with change too: stripes while
  the sound holds, figures when it moves.
- Every SDXL-Turbo layer gets a latent noise floor of 0.15.
- `Luma` masks use the source's brightness rescaled within each frame, so `lo`/`hi` select "the brightest
  part" whatever colours the source model drifts to.
- `window`: the hidden mask layer is SDXL-Turbo (smooth fields instead of dashes); the grain is SD-Turbo at
  strength 0.8.

## Second round (after the changes)

| Scene | Drone | Noise | Ambient |
|---|---|---|---|
| `window` | black start, then the SD1.5 world fills the whole disc (beads, then people); the mask hardly cuts | same, with dark SD-Turbo grain breaking through: the best texture contrast so far | same arc; the window idea still does not read |
| `tides` | warm, slow; the outer ring now holds small figures on green (the SDXL-Turbo attractor) | bleached and grey as intended; garden, wallpaper, street | cool grey centre with a green ring; static |
| `horizon` | still a flat pale ring | small centre only (the band sits high because the noise is bright) | works: a sepia drawing (stag, birds) in a ring that tightens and opens with the sound |

Still to fix: `window` needs a much higher threshold (`lo` around 0.6 to 0.8) so only the brightest
fields open; `horizon` on the drone needs more noise or a different model; `tides` needs the ring to vary.

## Open questions

- Hexagon seams are always visible where cells are dense. A cell picture could fade towards its edges more,
  or the whole-dome layers could carry more of the piece and cells stay rare.
- Model switches per section (`tides`) are hard to see when the layer is slow; a switch could come with a
  short dip to black or a burst of latent noise.
- Colour: the graded looks read as "tinted", not as a palette. Try grading towards 2 or 3 fixed colours per
  section, or let one layer's hue drive another's tint.
