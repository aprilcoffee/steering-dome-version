# Critique: Steering versions A, B and C as an audio-visual work

Written 2026-12-19 after watching the test renders (`7_rings`, `8_form`, `9_pulse`) and their dome mock-ups.
The question here is not whether the system works, but whether it holds up as an audio-visual piece in a dome,
judged the way any AV work would be.

## What works

- **The premise is visible.** Different models really do produce different worlds (birds, rooms, chrome, faces),
  and a change of model reads as a change of world. That is the strongest material in the project.
- **Outward-facing cells** suit the dome: from any seat some pictures are upright.
- **Silence as "nobody steering"** is a good idea, and version C finally makes silence visible.

## Problems

### 1. No figure and ground
All 37 cells are always full, equally bright, equally dense and equally sized. The eye has nowhere to go and
nothing to rest on. In a dome this is worse than on a screen: the image fills the whole field of view, so
uniform density reads as visual noise, not as an image. A new style arriving at the centre (version B, C) is
a single hexagon changing inside a field that is already busy, and it is barely noticed.

### 2. Darkness is not used
The piece starts full and stays full. Silence in version C is a uniform dim olive, not darkness. Dome work
gets most of its power from black: the space disappears and whatever is lit floats. Starting from black,
letting the sound bring things into existence, and letting them go back to black would give the piece an arc
and make every visible area mean something.

### 3. One tempo
Every cell changes at the same rate (6 or 12 generations a second). Nothing is slow and nothing is still, so
nothing is fast either. A dome image needs layers of time: a ground that changes over tens of seconds, a
middle layer that breathes with the sound, and rare fast accents.

### 4. Motion is stutter, not motion
At 6 to 12 generations a second each new generation is a jump. The ffmpeg cross-fade (version B) smooths it
into a blur, and without it (A, C) it flickers. Neither reads as morphing. Smooth change needs each picture to
be shown as a continuous blend between generations at the display frame rate, with the generation rate
chosen per layer.

### 5. Hit to cell is a visualiser
"Each hit lights the next cell" is one-to-one, Mickey-Mousing. It is legible for kicks and ticks, but the
final sound will be ambient, drone and noise, which has few onsets. With that music, versions A and C would
mostly sit still, while version B would change style only at the rare section boundaries. The mapping has to be
built on continuous features (level, band balance, brightness, noisiness, slow change) with onsets as rare
accents.

### 6. Colour is left to the models
The palette is whatever the current model's attractor happens to be: olive for SDXL-Turbo, magenta for SD1.5,
grey for SD2.1. There is no colour dramaturgy, and model changes are colour cuts. Colour could be a direct,
continuous response to the sound (dark and desaturated for drone, colour opening with brightness, white noise
as bleached or grainy light), while the models supply the content.

### 7. The grid is always on
Hexagon seams are visible all the time and read as an interface. The grid is useful as a structure for the
sound, but it should not be the only structure: large soft regions, a single whole-dome image, and cells
that appear only where the sound is would all break it up.

### 8. No arc
Thirty seconds of the same density with style changes is a demo, not a form. Even a test should have an
opening (black, something emerges), a development, a peak and a release.

## What the experiments test

| Problem | Experiment |
|---|---|
| No figure and ground, darkness | Start from pure black. The sound opens soft regions; everything else stays black. |
| One tempo | Layers with their own generation rate: a slow whole-dome ground, a breathing middle, fast accents. |
| Stutter | Each layer shows a continuous blend between its last two generations at 30 fps. |
| Visualiser mapping | Continuous features (level, bands, brightness, noisiness) drive reveal, speed, strength and colour. Onsets only add accents. |
| Colour left to models | A grade per layer driven by the sound: saturation, tint, exposure. |
| Grid always on | Whole-dome layers, and large soft blobs from one model used as a mask for another. |
| No arc | Test tracks with a form: emergence, build, noise peak, silence, return. |
