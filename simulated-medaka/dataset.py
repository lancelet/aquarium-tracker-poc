#!/usr/bin/env python3
"""List the labelled sequences a training run can draw on, synthetic and real together, in one index file.

    python dataset.py [--val-share 0.15] [--real-clips ../footage/clips.tsv --real-dir ../data/clips]      # writes data/dataset.json and prints a summary

Every entry has the same shape whether it was rendered or filmed, so a loader need not care, and a small real
labelled set can be mixed in at any ratio later (published work on synthetic fish finds 5-10% real closes most of
the gap that synthetic-only training leaves):
    {name, domain "synthetic"|"real", split, dir, frames (pattern), labels (COCO-style JSON, see labels.py),
     n_frames, width, height, fps, labelled}
Synthetic: every data/seq/*/ that has labels.json and frames/. Split: by a hash of the name, so adding
sequences never moves old ones between splits; no synthetic sequence is ever put in "test".
Real: only when asked for, since real clips are not kept in this folder: --real-clips LIST --real-dir DIR adds the clips of
the list, found at DIR/<name>/, with the split written in the list; `labelled` is true once DIR/<name>/labels.json exists.
"""
import argparse
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SIMULATED_MEDAKA_DATA", os.path.join(ROOT, "data"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--real-clips", help="the list of real clips to add (tab-separated: name, source, start, seconds, split)")
    ap.add_argument("--real-dir", help="the folder holding one folder of frames per real clip")
    a = ap.parse_args()
    entries = []
    seqs = os.path.join(DATA, "seq")
    for name in sorted(os.listdir(seqs)) if os.path.isdir(seqs) else []:
        d = os.path.join(seqs, name)
        lab = os.path.join(d, "labels.json")
        if not (os.path.isfile(lab) and os.path.isdir(os.path.join(d, "frames")) and os.path.isfile(os.path.join(d, "sequence.json"))):
            continue
        with open(lab) as fh:
            data = json.load(fh)
        with open(os.path.join(d, "sequence.json")) as fh:
            meta = json.load(fh)
        have = sum(1 for im in data["images"] if os.path.exists(os.path.join(d, im["file_name"])))
        if have < len(data["images"]) or meta["frames"] != len(data["images"]):
            continue                                              # partial renders and test stills are not training data
        h = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        entries.append({"name": name, "domain": "synthetic", "split": "val" if h < a.val_share else "train", "dir": d,
                        "frames": "frames/%05d.jpg", "labels": "labels.json", "n_frames": len(data["images"]),
                        "width": data["images"][0]["width"], "height": data["images"][0]["height"], "fps": meta["fps"],
                        "labelled": True, "backdrop": meta["scene_params"].get("backdrop", "scene"), "seed": meta["seed"],
                        "n_tracks": len({x["track_id"] for x in data["annotations"]}), "n_annotations": len(data["annotations"])})
    if a.real_clips:
        if not a.real_dir:
            ap.error("--real-clips needs --real-dir")
        for line in open(a.real_clips):
            if line.startswith("#") or not line.strip():
                continue
            name, source, start, seconds, split = line.rstrip("\n").split("\t")
            d = os.path.join(os.path.abspath(a.real_dir), name)
            entries.append({"name": name, "domain": "real", "split": split, "dir": d, "frames": "%05d.jpg", "labels": "labels.json",
                            "source": source, "start": start, "seconds": float(seconds),
                            "cut": os.path.isfile(os.path.join(d, "clip.json")), "labelled": os.path.isfile(os.path.join(d, "labels.json"))})
    out = os.path.join(DATA, "dataset.json")
    with open(out, "w") as fh:
        json.dump({"sequences": entries}, fh, indent=1)
    for dom in ("synthetic", "real"):
        for split in ("train", "val", "test"):
            sel = [e for e in entries if e["domain"] == dom and e["split"] == split]
            if sel:
                print(f"{dom:10s} {split:5s} {len(sel):3d} sequences, {sum(e.get('n_frames', 0) for e in sel):6d} labelled frames, "
                      f"{sum(1 for e in sel if e['labelled'])} labelled")
    print(out)


if __name__ == "__main__":
    main()
