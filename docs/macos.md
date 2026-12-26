# Liberty on Apple Silicon: performance work

This branch makes [Liberty](https://github.com/Funkapppeee/liberty) lighter on a MacBook Air M1. The engine
is the work of its original author; this fork adds the commits listed below on top of `4a9d7ac`.

The changes were written with AI assistance (Claude), and so were the measurements' tooling and this
page. The goal is 45 fps in macOS Low Power Mode without lowering picture quality. **It is not reached yet.**

No game files are included, here or in the commits. See [NOTICE.md](../NOTICE.md) and
[CLEANROOM.md](../CLEANROOM.md), which this fork follows.

## What runs

Liberty at `4a9d7ac` built and opened the city on macOS without source changes (MacBook Air M1, 16 GB,
macOS 27, Metal through Bevy 0.16). Set `LIBERTY_GAME` to your own copy of the game:

```
cargo build --release -p liberty-view
LIBERTY_GAME="/path/to/GTAIV" target/release/liberty-view --city city
```

`cargo test --workspace` passes on Linux with every commit applied. Tests that compare against measurements
of the original game skip themselves, because those measurements are not in the repository.

## Status of each change

**Measured** means timed on the M1. **Not measured** means it compiles, and its effect in the game is unknown.

| Commit | What it does | Status |
|---|---|---|
| Wall push | Pedestrians test only the collision cells they touch | Measured: 17-19 % less CPU |
| Water material | Stops touching the water material every frame | Measured: 9-11 % less CPU |
| Chunk streaming | Hands a new map area over across several frames | Measured, with a cost: shorter freezes, but areas appear about three times later, see below |
| Car loading | Decodes car models in the background, reuses up to 24 | Not measured |
| Pedestrian loading | The same for pedestrians, up to 32 | Not measured |
| Ragdoll solver | Batches contact solves, drops far triangles early | Measured without the game window, see below |
| Ragdoll arm reach | Finds the best arm pose without scoring every candidate in full | Measured without the game window, see below |
| Single render pass | Opaque and transparent in one pass, so tile memory isn't written out | Not measured; same picture in one synthetic scene on a software renderer |
| Opaque textures | Draws textures with an unused alpha channel as opaque | Not measured, pictures not compared yet |
| Background sound | Reads, decodes and mixes sound off the main thread | Not measured, not listened to yet |
| Frame-rate pacing | Weapon fire rate no longer drops with the frame rate | Not tested in the game |
| Glow and radar | Lights only new materials, decodes radar tiles ahead | Not measured |
| Occlusion count | A counter, off by default: how much is hidden behind buildings | Measurement tool only |

The two measured CPU savings barely changed the frame rate: that run was already near the display's 60 Hz limit.

## Measurements

MacBook Air M1. These are single runs or pairs of runs, and two identical runs differed by about 2 fps.

### Ragdolls

Low Power Mode, 10 bodies at once, no window, using the models and streets of an owned copy of the game.
Milliseconds per frame; the resulting bone poses were identical before and after.

| Case | Original | With both ragdoll commits |
|---|---|---|
| Falling, hands out | 41.2 | 7.1 |
| Hit by a car | 25.6 | 4.1 |
| Slow car pushing | 52.4 | 10.9 |
| Shot | 22.2 | 4.2 |

At 45 fps a whole frame lasts 22 ms. This has not been confirmed during play.

[`bench/ragdoll`](../bench/ragdoll) repeats the solver comparison on made-up bodies, with no game files.
It covers only the solver commit, not the arm reach one.

### New map areas

The same walk at 1920x1080 in Low Power Mode, two runs of each version:

| On entering an area | Without the commit | With it |
|---|---|---|
| Worst freeze | 326-693 ms | 82-297 ms |
| Time until the area appears | 2-4 s | 6-11.5 s |

So this is a trade, not a fix: buildings appear about three times later, the one big freeze becomes several
small stutters, and one area did not finish loading during the test. A second version, which creates the
textures on a background thread, is written but not measured, and is not in this branch.

### Where the time goes

Fixed camera, 1920x1080, 4x MSAA, same build:

| | Normal | Low Power Mode |
|---|---|---|
| Frame rate | 59 fps | 33 fps |
| GPU time per frame | 13 ms | 29.5 ms |

One run each, the first on battery and the second on the charger. In Low Power Mode, removing MSAA only went
from about 34 to 37 fps, so it stays at 4x. At 1280x720 the GPU took about 12 ms and the game still ran at
about 40 fps, so something else limits it there. That is still open.

## Known problems

- With the chunk streaming commit, new areas appear late and still cause stutters (see above).
- A car can end up under the street after a hard fall. Liberty does this without these changes too.
- A piece of ground is missing in the starting view, and one car's chrome has no texture.

## Next

Measure the remaining commits in the game one at a time, compare pictures, then look at static shadow
caching and skipping objects hidden behind buildings.
