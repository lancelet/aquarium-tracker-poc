# fishnet (PyTorch)

One network that finds, outlines, follows and measures every medaka in the tub video: masks, centres of mass,
key points, motion vectors, body coordinates, length and sex, and an identity embedding, with a tracker on top.
Trained on the labelled synthetic sequences of `../simulated-medaka` and the unlabelled real video.
This is the PyTorch prototype; `../fishnet-large` is where the Lean version will go if this works.

## Steps (on hercules, each through `run.sh`, which insists on a clean checkout and records the commit)

    V=/data/raw/medaka-tub-28.mkv; R=/data/fishnet/real
    ./run.sh python -m fishnet.pack --all /seq /data/fishnet/packed          # synthetic sequences -> flat arrays
    ./run.sh python -m fishnet.real pool $V $R/pool-train --split train       # real frames, 2 a second
    ./run.sh python -m fishnet.real pool $V $R/pool-val --split val --fps 1
    ./run.sh python -m fishnet.real pool $V $R/pool-test --split test --fps 1
    ./run.sh python -m fishnet.real clips $V $R/clips /work/footage/clips.tsv  # the labelled-clip stretches, every frame
    for p in train val test; do ./run.sh python -m fishnet.real plates $R/pool-$p; done
    ./run.sh -d pre python -m fishnet.pretrain --pool $R/pool-train --val-pool $R/pool-val --out /data/fishnet/runs/pre

## Layout

    fishnet/config.py     output channels, flag bits, scales
    fishnet/pack.py       a labelled sequence -> arrays a loader can crop without decoding
    fishnet/real.py       the real video -> frame stores, empty-tub pictures, where the fish are
    fishnet/data.py       windows of synthetic frames (in pairs), crops of real frames, colour changes
    fishnet/model.py      the network
    fishnet/losses.py     targets and losses; the hide-the-cells task
    fishnet/pretrain.py   pre-training on real frames
    docker/, run.sh       the container and how to run in it
