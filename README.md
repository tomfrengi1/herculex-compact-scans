# Compact scans for HerculeX

**The rebuilt scans of 23 December, readable in [HerculeX](https://github.com/adambetka2/HerculeX) and in other tools that only know the old format.**

![Two pages of the rebuilt PHerc1447, read through this patch, next to their published ink labels](traced_and_read.png)

On 22 and 23 December 2026 the Vesuvius Challenge published 27 scans: 19 rebuilt ones and 8 new ones. The scans are the team's work, this repository only opens them. They exist only as Zarr 3 with the `vc-delta3d` codec. HerculeX and many other tools read plain Zarr 2, so they stop:

```
PHerc0211 20261223201402 has no published m7 or CT zarr: pass --m7 or --ct-url
```

This patch makes all 27 open. No reader in HerculeX had to change, and nothing is converted on disk.

## Use it

```sh
git clone https://github.com/tomfrengi1/herculex-compact-scans
git clone https://github.com/adambetka2/HerculeX && cd HerculeX
git apply ../herculex-compact-scans/herculex-compact-scans.patch
pip install numpy 'vc-delta3d>=0.3.2'
./run.sh compact-scans --refresh --list
./run.sh compact-scans unwrap --mode wsm PHerc0211:20261223201402
```

It needs Python 3.12 or newer, because the decoder does. `--list` names the 27 scans. Put `compact-scans` in front of any `./run.sh` command. Leave it out and HerculeX is exactly what it was.

An unwrap also needs the scroll's curl and centre line. None is published for these scans yet. For a rebuilt scan, start from the `curl.json` and `sheet/axis.json` of the old one: by my measurement the papyrus moved by less than 2 voxels sideways and less than 80 along the height.

## Before and after

The first step of an unwrap (`./run.sh unroll --mode wsm SCROLL SCAN plan`), run with HerculeX itself. For this test the curl and the centre line were placeholders, because the step needs them to exist, not to be right:

| | HerculeX c1fe85f | With the patch |
|---|---|---|
| 19 rebuilt scans | 0 start | 19 start |
| 8 new scans | 0 start | 8 start |

![19 rebuilt scans opened by HerculeX](rebuilt_scans_opened.png)

## From a rebuilt scan to ink

**No full unwrap was run.** `--mode wsm` needs Linux with an NVIDIA card, and the computer I measured on has none. What I ran instead, on a processor only, is the way from the rebuilt scan to ink on two [published pages of PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) that come with ink labels:

1. HerculeX's own tracer (`unroll-trace`) made the sheets in 22 boxes of 896 voxels along the pages. It worked on the published m7 prediction of the *old* scan, moved to the heights of the rebuilt one.
2. HerculeX's own `fetch.py` read the rebuilt scan `20261223155235` through this patch.
3. [Reader v3](https://huggingface.co/domenicor046/reader-v3), HerculeX's default ink model, read the ink on the pieces that lie on the pages: 25 of the 5,450 pieces it traced.

| Page | Papyrus with labels | HerculeX's sheet within 4 voxels | Reader v3 against the labels (AUC) | The same pieces on the old scan |
|---|---|---|---|---|
| w058 | 2.87 cm² | 82.1% | **0.858** (95% range 0.822 to 0.889) | 0.851 |
| w060 | 2.40 cm² | 84.6% | **0.797** (95% range 0.752 to 0.836) | 0.782 |

What this does not show:
- The sheets do not come from the new voxels, only the ink does. No surface prediction is published for the rebuilt scans yet.
- It shows that HerculeX's programs open and read a rebuilt scan, not that HerculeX unwraps one. Its `wsm` mode ran only up to the first step.
- The pages also decided where the boxes went and which pieces were read. The pages were made with other software, so 82% and 85% mean agreement with them, not proof that either is right. "Within 4 voxels" is measured across the sheet, with up to 6 voxels sideways, and the AUC covers only the papyrus that matched.
- The text on w060 is faint: the author of Reader v3 calls its faintest window not legible for any 9 µm model he tested.
- The boxes were traced one by one and not joined, so you see their borders.
- Reader v3 ran in PyTorch, not in HerculeX's own graphics card code.
- The rebuilt scan does not read clearly better than the old one here: the difference is +0.007 on w058 and +0.015 on w060, and both ranges include zero. [Keethesh measured a small gain](https://github.com/keethesh/vctomo-ink) with Reader v3 on the same two pages.

The ink labels, by YoussefMoNader, were used for scoring only.

## Is it right, and is it fast?

| Check | Result |
|---|---|
| 20 scans that are published in both formats, read through this server and compared with the plain copy | 250,206,336 voxels, 0 differ |
| Five of HerculeX's readers on the rebuilt PHerc0211 (`plan.py`, `fetch.py`, `atlas_ct.c`, `fetch_volume.c`, and `scans.h` through a small test program), compared with a separate reader | 432,265,058 voxels, 0 differ |
| Speed of HerculeX's chunk reader (`atlas_ct.c`, PHerc0211) | 38 million voxels a second on the rebuilt scan, 29 on the old one from the bucket |
| Speed of HerculeX's `fetch.py` (PHerc1447, 16 boxes, while other programs ran) | 51 million voxels a second on the rebuilt scan, 77 on the old one: slower |
| Memory of the server | 0.63 GB at most |
| HerculeX's own checks (`./run.sh check cpu`) | 37 passed, 0 failed. `wsm_golden.sh` uses random numbers and sometimes fails, also without this patch (1 of 8 runs without, 2 of 8 with) |

Measured on a cloud computer with 2 CPU cores, 8 GB of memory and no graphics card. What each script printed is in [measurements.md](measurements.md).

![The same place in the old and in the rebuilt scan](old_and_rebuilt.png)

## Other tools

The program also runs without HerculeX:

```sh
python compact_scans.py --catalog metadata.json --refresh
```

Every one of the 27 scans is then a plain Zarr 2 at `http://127.0.0.1:8766/SCROLL/volumes/NAME.zarr`, with the names that `--list` prints. The scan readers of [windcon](https://github.com/praysimanjuntak/windcon) and [hercUNet](https://github.com/jimmylomro/hercUNet) and the `ct-copy` function of [ink-sdk](https://github.com/LimeGS/ink-sdk) stop on these scans today. With this address they read them, 0 voxels differ, without a change to their code.

## How it works

A small server on your own computer (`127.0.0.1` only) gets the 64-voxel pieces that a tool asks for from the public bucket, decodes them and hands them out as plain 128-voxel chunks, whole or by byte range. It asks for the pieces of a chunk side by side, to lose little time. While it runs, HerculeX's scan catalog lists these scans with a plain address. When it ends, the entries go away. After a crash, `./run.sh compact-scans --remove` cleans up.

Good to know:

- Name the scan. While the server runs, a bare scroll name can choose a new scan over an old one.
- Two commands at once: start `./run.sh compact-scans` alone in one terminal and leave it running, then run both.
- Keep the default port. The address is part of HerculeX's record of finished work, so another port traces finished units again.
- When the team publishes plain copies, you don't need this any more, and the program leaves those scans alone.

## Test

Inside HerculeX, with the patch: `sh ../herculex-compact-scans/try_it.sh` shows the error and then the working step on the smallest scan. Run `./run.sh setup` before it.

`sh tests/compact_scans_e2e.sh` inside HerculeX, 9 seconds, no network. It makes a small compact scan, reads every chunk back, and checks that the catalog is clean after a hang-up, a crash, an interrupt and a finished command.

`before_after.py`, `exact_http.py` and `speed.py` make the first table and the lines on correct voxels, speed and memory. Set `HERCULEX` (with the patch, built), `HERCULEX_BEFORE` (without it) and `CATALOG` (the bucket's `metadata.json`) first. The scripts for the two pages use helper code that is not in this repository.

## Licence

MIT, like HerculeX. Scan pictures: Vesuvius Challenge open data, CC BY-NC 4.0. The code and the measurements were made with an AI model (Claude).
