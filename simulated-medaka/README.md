# Simulated medaka

Everything needed to make the synthetic training data: labelled video of medaka in a tub, rendered in Blender.
Nothing here reads, imports or runs a file outside this folder. Copying the folder (without `data/`) to another
machine is the whole install, given Blender 5.3 and a Python with numpy, scipy and opencv (plus ffmpeg).

## Steps

    blender -b -P generate.py -- --out data/seq/NAME --seed 1 --frames 240 --fish 14 --cast-seed 1 --backdrop matched
    blender -b data/seq/NAME/scene.blend -P render.py -- --samples 256
    python post.py data/seq/NAME                  # the phone's look: grading, glow, noise, compression -> frames/
    python labels.py export data/seq/NAME         # labels.json, mot/gt.txt, flow/ (motion vectors)
    python labels.py check data/seq/NAME          # label_check.json: do masks, key points and pictures agree
    python labels.py overlay data/seq/NAME        # overlay.mp4, to look at
    python dataset.py                             # data/dataset.json: the index of every finished sequence

`batch/run.sh NAME ...` does the first six in one go. Each script's own header says what it writes.

## Layout

    generate.py        the tub, a shoal from assets/medaka.blend, and their motion -> scene.blend, sequence.json
    render.py          pictures and the ground-truth passes (masks, visibility, body coordinates)
    post.py            rendered picture -> a frame as the phone would have recorded it
    labels.py          ground truth -> label file, motion vectors, checks, overlay
    dataset.py         index of finished sequences, with train and validation splits
    scene/             what generate.py builds from: the built tub (scene.py), the photographed tub (matched.py),
                       the water surface (water.py), swimming (behaviour.py), a different tub per seed (vary.py)
    fish/              the shading that gives each fish of a cast its own skin (shade_gummy.py and what it runs)
    real/              measurements of the real footage that the scene was tuned against, and the comparison
    view/              films for people: motion vectors, real beside synthetic
    batch/             the runs: one sequence (run.sh), rendering on the server (push.sh, remote.sh), sets 1 to 3
    assets/            inputs, see below
    data/              everything produced; not in git

`SIMULATED_MEDAKA_DATA` moves `data/` elsewhere.

## Inputs (assets/)

- `medaka.blend`: the fish. Collections `medaka` (female) and `medaka_male`, each with body, eyes, fins, scales,
  organs, skeleton, drivers and materials. See "The fish" below.
- `tub_calm/`: the tub of the footage, read out of a fish-free photograph by `real/fit_plate.py` and calibrated
  with `real/match.py`. The backdrop `matched` builds its scene from this.
- `iridophore/`: baked reflectance of guanine-crystal stacks, read by `fish/iridophore.py`. Baked by the
  repository's `optics/`, which is not needed here.

## The fish

`medaka.blend` is an input, not something these scripts can make again. It began as a model built by script from
two CC0 scans (ffish.asia), and was then reshaped against photographs and published measurements and shaded, much
of it by hand in a Blender session. That session was saved on 2026-12-26 with the "tub" look applied (the pale
blue-white fish of the footage) and used for sets 1 to 3 under the name `looks_gummy_v7/tub.blend`.
`fish/make_asset.py` wrote `medaka.blend` from it on 2026-12-27, keeping only the two fish and what they depend
on (30 objects of the session's 129). A scene generated from either file is the same, object for object.

Keep a copy of this file somewhere safe.

## The real footage

`real/` and `view/deliver.py` read the source video, which is not kept here. Name it with `MEDAKA_FOOTAGE`, or put
or link it at `data/footage/medaka-tub-28.mkv`. Generating data does not need it: what was measured from it is
already in `assets/tub_calm/` and in the numbers in the scripts.

`dataset.py --real-clips LIST --real-dir DIR` adds real labelled clips to the index.

## On the render server

    batch/push.sh                                  # code and assets -> hercules:/data/render-server/simulated-medaka/
    ssh hercules 'cd /data/render-server/simulated-medaka && mkdir -p data/batch &&
        setsid nohup sh batch/set3.sh >> data/batch/set3.log 2>&1 < /dev/null &'

The server needs, in the folder above this one: Blender 5.3.1 unpacked, and `pydeps/` with scipy; and the images
`blender-render:5.3.1` and `aquarium-tracker-poc:44f11d13e25f`. `push.sh` writes `VERSION`, which `labels.py`
records in each label file.
