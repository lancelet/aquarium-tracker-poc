# fishnet (PyTorch)

One network that finds, outlines, follows and measures every medaka in the tub video: masks, centres of mass,
key points, motion vectors, body coordinates, length and sex, and an identity embedding, with a tracker on top.
Trained on the labelled synthetic sequences of `../simulated-medaka` and the unlabelled real video.
This is the PyTorch prototype; `../fishnet-large` is where the Lean version will go if this works.

## Steps (on hercules, each through `run.sh`, which insists on a clean checkout and records the commit)

    V=/data/raw/medaka-tub-28.mkv; R=/data/fishnet/real; P=/data/fishnet/packed; RUNS=/data/fishnet/runs
    ./run.sh python -m fishnet.pack --all /seq $P                              # synthetic sequences -> flat arrays
    ./run.sh python -m fishnet.real pool $V $R/pool-train --split train        # real frames, 2 a second
    ./run.sh python -m fishnet.real pool $V $R/pool-val --split val --fps 1
    ./run.sh python -m fishnet.real pool $V $R/pool-test --split test --fps 1
    ./run.sh python -m fishnet.real clips $V $R/clips /work/footage/clips.tsv  # the labelled-clip stretches, every frame
    for p in train val test; do ./run.sh python -m fishnet.real plates $R/pool-$p; done

    # 1. pre-train on real frames alone: fill in hidden cells
    ./run.sh -d pre-a python -m fishnet.pretrain --pool $R/pool-train --val-pool $R/pool-val --out $RUNS/pre-a
    # 2. train on the synthetic labels, with the hidden-cells task on real frames alongside
    ./run.sh -d train-a python -m fishnet.train --packed $P --val set3-0309,set3-0312 --real-pool $R/pool-train \
        --init $RUNS/pre-a/model.pt --encoder-lr 0.5 --steps 20000 --out $RUNS/a
    # 3. score on the held-out synthetic sequences; the same with --oracle scores the labels themselves (the ceiling)
    ./run.sh python -m fishnet.evaluate --model $RUNS/a/model.pt --packed $P --seqs set3-0309,set3-0312 --out $RUNS/a/eval
    # 4. run on the real clips: consistency numbers, films, and stills to check by eye
    ./run.sh python -m fishnet.evaluate_real --model $RUNS/a/model.pt --clips $R/clips --pools $R --out $RUNS/a/real --films --stills 6

Logs of detached runs are in `/data/aquarium-tracker-poc/fishnet/logs/NAME.log`; each run directory has `run.json`
(the command and commit) and `log.jsonl`.

## What the network gives, per frame

Per pixel, at full size: fish or not, body (not fin) or not, the full outline including hidden parts, and a map of
centres. One value per 2x2 pixels: the offset to the fish's centre of mass, to each of six key points (snout, left
and right eye, middle, tail base, tail tip), the motion from the last frame and to the next, body coordinates
(along, across, depth), length, sex, girth and depth, and a 16-number identity embedding.

`decode.py` turns these into a list of fish: peaks of the centre map, the pixels whose offsets vote for each, and
the mean of everything else over those pixels. `tracker.py` pairs each frame's fish with the last frame's using the
network's own motion, and afterwards joins tracks broken by a fish going out of sight.

## Tests

    python -m unittest discover -s tests -t .        # seconds, no GPU, no data: they make a toy sequence

One file per module. `tests/test_evaluate.py` puts the labels themselves through decoding, tracking and scoring and
expects perfect scores, which is the check that those three agree with the label format.

## Layout

    fishnet/config.py         output channels, flag bits, scales
    fishnet/pack.py           a labelled sequence -> arrays a loader can crop without decoding
    fishnet/real.py           the real video -> frame stores, empty-tub pictures, where the fish are
    fishnet/data.py           windows of synthetic frames (in pairs), crops of real frames, colour changes
    fishnet/model.py          the network
    fishnet/losses.py         targets and losses; the hide-the-cells task
    fishnet/pretrain.py       pre-training on real frames
    fishnet/train.py          training
    fishnet/decode.py         per-pixel outputs -> fish
    fishnet/tracker.py        fish -> tracks
    fishnet/infer.py          run a model over a sequence
    fishnet/metrics.py        scores against labels
    fishnet/evaluate.py       score on labelled synthetic sequences
    fishnet/evaluate_real.py  run on real clips; numbers that need no labels
    fishnet/video.py          the overlay film
    tests/                    as above
    docker/, run.sh           the container and how to run in it
