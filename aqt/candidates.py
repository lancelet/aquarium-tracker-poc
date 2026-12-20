"""Find candidate animals on key frames and have them reviewed before tracking.

Tracking is the slow step, and every false detection it is given costs time
and leaves a junk track. So the detector first casts a wide net on key frames
only (a few per second), a reviewer says which candidates are animals, and
only those go on to aqt.label_video.

  detect  Run the detector on a key frame every --every seconds and link
          detections of the same thing across key frames into candidates.
          Writes detections.json.
  link    Redo the linking of an existing detections.json with other settings.
  sheets  Write contact sheets, one row per candidate: up to --samples key
          frames, cropped from the full-resolution video, as-is and then with
          the detection boxed. Writes candidates.json alongside.
  apply   Read verdict files ({"<candidate id>": verdict or {"verdict": ...,
          "note": ...}}; verdict is shrimp | fish | snail | none | unsure) and
          write accepted.json: the same key frames with only the detections of
          candidates judged shrimp or fish, relabelled with the verdict.

Usage (inside the container):
  python -m aqt.candidates detect --video v.mkv --start 120 --duration 20 --out d
  python -m aqt.candidates sheets --detections d/detections.json --out d/sheets
  python -m aqt.candidates apply --detections d/detections.json \\
      --verdicts d/verdicts/*.json --out d/accepted.json --reviewer "who"
  python -m aqt.label_video --video v.mkv --start 120 --duration 20 \\
      --detections d/accepted.json --out d/tracked
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from aqt import CLASSES
from aqt.review import TILE, compose
from aqt.video import probe, read_frames

TRACKED = ("shrimp", "fish")


def link(keys, width, min_score, reach=3.0, min_brief_score=0.3):
    """Give each detection a candidate id; return the candidates worth reviewing.

    A detection continues a candidate when it is the nearest one to where the
    candidate was last seen, within `reach` body lengths, and of similar size.
    A candidate may go unseen for two key frames, or for six if it reappears
    in the same place. Candidates need one detection scoring min_score, and
    ones seen only once or twice need min_brief_score.
    """
    open_cands = []     # {"id", "box", "key"}
    members = defaultdict(list)
    next_id = 1
    for k, key in enumerate(keys):
        dets = key["detections"]
        open_cands = [c for c in open_cands if k - c["key"] <= 6]
        pairs = []
        for i, det in enumerate(dets):
            x0, y0, x1, y1 = det["box"]
            for c in open_cands:
                cx0, cy0, cx1, cy1 = c["box"]
                dist = (((x0 + x1) - (cx0 + cx1)) ** 2 + ((y0 + y1) - (cy0 + cy1)) ** 2) ** 0.5 / 2
                size = max(cx1 - cx0, cy1 - cy0)
                ratio = ((x1 - x0) * (y1 - y0)) / max((cx1 - cx0) * (cy1 - cy0), 1.0)
                limit = (reach if k - c["key"] <= 2 else 0.5) * size + 0.005 * width
                if dist <= limit and 1 / 3 <= ratio <= 3:
                    pairs.append((dist, i, c["id"]))
        taken_det, taken_cand = set(), set()
        by_id = {c["id"]: c for c in open_cands}
        for dist, i, cid in sorted(pairs):
            if i in taken_det or cid in taken_cand:
                continue
            taken_det.add(i)
            taken_cand.add(cid)
            dets[i]["candidate"] = cid
            by_id[cid].update(box=dets[i]["box"], key=k)
        for i, det in enumerate(dets):
            if i not in taken_det:
                det["candidate"] = next_id
                open_cands.append({"id": next_id, "box": det["box"], "key": k})
                next_id += 1
        for det in dets:
            members[det["candidate"]].append((k, det))

    candidates = []
    for cid, items in sorted(members.items()):
        best = max(det["score"] for _, det in items)
        if best < (min_score if len(items) > 2 else min_brief_score):
            continue
        xs = [(d["box"][0] + d["box"][2]) / 2 for _, d in items]
        ys = [(d["box"][1] + d["box"][3]) / 2 for _, d in items]
        votes = defaultdict(float)
        for _, d in items:
            votes[d["label"]] += d["score"]
        candidates.append({
            "id": cid, "seen": len(items), "of": len(keys),
            "first_key": items[0][0], "last_key": items[-1][0],
            "max_score": round(best, 2), "moved_px": round(max(max(xs) - min(xs), max(ys) - min(ys))),
            "detector_class": CLASSES[max(votes, key=votes.get)],
        })
    return candidates


def detect(args):
    import torch

    from aqt.detect import DETECTORS, detect_tiled
    from aqt.detect_trial import PROMPT_SETS, split_prompts
    from aqt.label_video import in_zone

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = probe(args.video)
    step = max(1, round(args.every * info["fps"]))
    texts, class_of = split_prompts(args.prompt_set)
    detector = DETECTORS[args.detector](prompts=texts)
    keys = []
    for i, frame in enumerate(read_frames(args.video, args.start, args.duration)):
        if i % step:
            continue
        det = detect_tiled(detector, frame, n=args.grid, class_of=class_of)
        keep = [n for n in range(len(det["boxes"]))
                if det["scores"][n] >= args.keep_score
                and not in_zone(det["boxes"][n], info["width"], info["height"])]
        keys.append({"frame": i, "detections": [
            {"box": [round(float(v), 1) for v in det["boxes"][n]],
             "score": round(float(det["scores"][n]), 4), "label": int(det["labels"][n])} for n in keep]})
        print(f"key frame {i:5d}: {len(keep)} detections", flush=True)
    candidates = link(keys, info["width"], args.min_score)
    data = {
        "info": {
            "git_commit": os.environ.get("GIT_COMMIT", "unknown"), "video": str(args.video),
            "start_s": args.start, "duration_s": args.duration, "fps": info["fps"],
            "source_width": info["width"], "source_height": info["height"], "every_s": args.every,
            "detector": detector.settings(), "prompt_set": PROMPT_SETS[args.prompt_set], "grid": args.grid,
            "keep_score": args.keep_score, "min_score": args.min_score,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        },
        "keys": keys, "candidates": candidates,
    }
    (out / "detections.json").write_text(json.dumps(data))
    print(f"{len(keys)} key frames, {sum(len(k['detections']) for k in keys)} detections, "
          f"{len(candidates)} candidates")


def relink(args):
    path = Path(args.detections)
    data = json.loads(path.read_text())
    for key in data["keys"]:
        for det in key["detections"]:
            det.pop("candidate", None)
    data["candidates"] = link(data["keys"], data["info"]["source_width"], args.min_score, args.reach)
    data["info"].update(min_score=args.min_score, reach=args.reach)
    path.write_text(json.dumps(data))
    print(f"{len(data['candidates'])} candidates")


def sheets(args):
    data = json.loads(Path(args.detections).read_text())
    info = data["info"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = None
    if args.only:
        only = {int(v) for v in json.loads(Path(args.only).read_text())}
    rows = [c for c in data["candidates"] if only is None or c["id"] in only]
    wanted = {c["id"] for c in rows}
    members = defaultdict(list)
    for k, key in enumerate(data["keys"]):
        for det in key["detections"]:
            if det["candidate"] in wanted:
                members[det["candidate"]].append((k, det))
    picks = defaultdict(list)       # key index -> [(candidate, slot, det)]
    for cid, items in members.items():
        count = min(args.samples, len(items))
        for slot, n in enumerate(np.linspace(0, len(items) - 1, count).round().astype(int)):
            picks[items[n][0]].append((cid, slot, items[n][1]))

    frame_of = {key["frame"]: k for k, key in enumerate(data["keys"])}
    crops = {}
    for i, frame in enumerate(read_frames(info["video"], info["start_s"], info["duration_s"])):
        for cid, slot, det in picks.get(frame_of.get(i, -1), []):
            x0, y0, x1, y1 = det["box"]
            side = int(min(max(args.context * max(x1 - x0, y1 - y0), 200), frame.shape[0]))
            cx0 = int(np.clip((x0 + x1) / 2 - side / 2, 0, frame.shape[1] - side))
            cy0 = int(np.clip((y0 + y1) / 2 - side / 2, 0, frame.shape[0] - side))
            raw = cv2.resize(frame[cy0:cy0 + side, cx0:cx0 + side], (TILE, TILE), interpolation=cv2.INTER_CUBIC)
            f = TILE / side
            marked = raw.copy()
            cv2.rectangle(marked, (int((x0 - cx0) * f) - 2, int((y0 - cy0) * f) - 2),
                          (int((x1 - cx0) * f) + 2, int((y1 - cy0) * f) + 2), (255, 255, 0), 1)
            crops[(cid, slot)] = (raw, marked)
    compose(out, rows, crops, lambda c: [
        f"cand {c['id']}", c["detector_class"], f"score {c['max_score']}",
        f"seen {c['seen']} of {c['of']}", f"moved {c['moved_px']}px"], lambda c: c["id"], samples=args.samples)
    (out / "candidates.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} candidates on {-(-len(rows) // 6)} sheets in {out}")


def apply(args):
    data = json.loads(Path(args.detections).read_text())
    verdicts, notes = {}, {}
    for path in args.verdicts:
        for key, value in json.loads(Path(path).read_text()).items():
            if isinstance(value, dict):
                notes[int(key)] = value.get("note", "")
                value = value["verdict"]
            verdicts[int(key)] = value
    bad = {v for v in verdicts.values() if v not in set(CLASSES) | {"none", "unsure"}}
    if bad:
        raise SystemExit(f"unknown verdicts: {sorted(bad)}")
    missing = sorted({c["id"] for c in data["candidates"]} - set(verdicts))
    if missing:
        raise SystemExit(f"no verdict for candidates: {missing}")
    counts = defaultdict(int)
    for c in data["candidates"]:
        c["verdict"] = verdicts[c["id"]]
        c["note"] = notes.get(c["id"], "")
        counts[c["verdict"]] += 1
    for key in data["keys"]:
        kept = []
        for det in key["detections"]:
            verdict = verdicts.get(det["candidate"])
            if verdict in TRACKED:
                kept.append(dict(det, label=CLASSES.index(verdict)))
        key["detections"] = kept
    data["info"]["review"] = {"reviewer": args.reviewer, "candidates": dict(counts)}
    Path(args.out).write_text(json.dumps(data))
    print(data["info"]["review"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--video", required=True)
    d.add_argument("--start", type=float, required=True)
    d.add_argument("--duration", type=float, default=20.0)
    d.add_argument("--out", required=True)
    d.add_argument("--every", type=float, default=0.5, help="seconds between key frames")
    d.add_argument("--detector", default="owlv2")
    d.add_argument("--prompt-set", default="wide")
    d.add_argument("--grid", type=int, default=2)
    d.add_argument("--keep-score", type=float, default=0.12, help="detections below this are discarded")
    d.add_argument("--min-score", type=float, default=0.2,
                   help="a candidate needs at least one detection this confident")
    d.set_defaults(run=detect)
    r = sub.add_parser("link")
    r.add_argument("--detections", required=True)
    r.add_argument("--min-score", type=float, default=0.2)
    r.add_argument("--reach", type=float, default=3.0)
    r.set_defaults(run=relink)
    s = sub.add_parser("sheets")
    s.add_argument("--detections", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--samples", type=int, default=4)
    s.add_argument("--context", type=float, default=3.0, help="crop side as a multiple of the box size")
    s.add_argument("--only", help="JSON list of candidate ids to include")
    s.set_defaults(run=sheets)
    a = sub.add_parser("apply")
    a.add_argument("--detections", required=True)
    a.add_argument("--verdicts", required=True, nargs="+")
    a.add_argument("--out", required=True)
    a.add_argument("--reviewer", required=True)
    a.set_defaults(run=apply)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
