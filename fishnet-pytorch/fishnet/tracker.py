"""Follow fish from frame to frame, in plain arithmetic: nothing here is learned.

Each frame's fish come from fishnet.decode with the network's own motion for them: `fwd`, where the fish will be in
the next frame, and `bwd`, where it was in the last. A track and a new fish are paired when the track's forward
guess lands near the fish and the fish's backward guess lands near the track; the identity embedding breaks ties.
A track with no fish coasts on its last velocity for up to `max_missed` frames with a widening search.

`stitch` then joins tracks that ended to tracks that began later, where the gap, the distance, the size and the
embedding all allow it.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

FAR = 1e6


class Tracker:
    def __init__(self, gate=0.45, min_gate=18.0, max_missed=45, emb_weight=0.3, new_at=0.4, widen=0.15, max_widen=3.0):
        self.gate, self.min_gate, self.max_missed, self.emb_weight = gate, min_gate, max_missed, emb_weight
        self.new_at, self.widen, self.max_widen = new_at, widen, max_widen
        self.live, self.next_id = {}, 1
        self.rows = []                                   # (frame, track, x, y, score, length), one per paired fish

    def step(self, t, xy, fwd, bwd, emb, length, score):
        """All arguments are arrays with one row per fish of frame t. Returns the track id of each."""
        xy, fwd, bwd, emb, length, score = (np.asarray(a, np.float64) for a in (xy, fwd, bwd, emb, length, score))
        n, ids = len(xy), list(self.live)
        assigned = np.zeros(n, np.int64)
        if ids and n:
            cost = np.full((len(ids), n), FAR)
            for i, tid in enumerate(ids):
                tr = self.live[tid]
                m = tr["missed"]
                reach = max(self.min_gate, self.gate * tr["length"]) * min(1 + self.widen * m, self.max_widen)
                if m == 0:
                    d = 0.5 * (np.linalg.norm(tr["xy"] + tr["fwd"] - xy, axis=1) + np.linalg.norm(xy + bwd - tr["xy"], axis=1))
                else:
                    d = np.linalg.norm(tr["xy"] + tr["vel"] * (m + 1) * 0.7 - xy, axis=1)
                c = d / reach + self.emb_weight * (1 - emb @ tr["emb"])
                cost[i] = np.where(d <= reach, c, FAR)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < FAR:
                    assigned[j] = ids[i]
        for j in range(n):
            if assigned[j]:
                tr = self.live[assigned[j]]
                step = (xy[j] - tr["xy"]) / (tr["missed"] + 1)
                tr["vel"] = step if tr["hits"] == 1 else 0.5 * tr["vel"] + 0.5 * step
                e = 0.9 * tr["emb"] + 0.1 * emb[j]
                tr.update(xy=xy[j], fwd=fwd[j], emb=e / max(np.linalg.norm(e), 1e-9), length=0.8 * tr["length"] + 0.2 * length[j],
                          missed=0, hits=tr["hits"] + 1)
            elif score[j] >= self.new_at:
                assigned[j] = self.next_id
                self.live[self.next_id] = {"xy": xy[j], "vel": np.zeros(2), "fwd": fwd[j], "emb": emb[j], "length": float(length[j]), "missed": 0, "hits": 1}
                self.next_id += 1
            if assigned[j]:
                self.rows.append((t, int(assigned[j]), xy[j, 0], xy[j, 1], score[j], length[j]))
        seen = set(assigned[assigned > 0].tolist())
        for tid in ids:
            if tid not in seen:
                self.live[tid]["missed"] += 1
                if self.live[tid]["missed"] > self.max_missed:
                    del self.live[tid]
        return assigned


def stitch(rows, embs, max_gap=60, speed=0.06, slack=1.0, min_cos=0.6, size_ratio=1.35, reach=4.0):
    """Join tracks across gaps. rows: array (n, 6) of (frame, track, x, y, score, length); embs: {track: mean embedding}.
    A track ending at frame a may continue as one starting at frame b > a if b - a <= max_gap, the distance is at most
    slack + speed * (b - a) body lengths and never more than `reach`, the lengths agree within size_ratio and the embeddings' cosine is at least
    min_cos. Returns {old track: new track}."""
    rows = np.asarray(rows, np.float64)
    tracks = sorted(set(rows[:, 1].astype(int)))
    first, last, length = {}, {}, {}
    for tid in tracks:
        r = rows[rows[:, 1] == tid]
        first[tid], last[tid], length[tid] = r[r[:, 0].argmin()], r[r[:, 0].argmax()], float(np.median(r[:, 5]))
    cost = np.full((len(tracks), len(tracks)), FAR)
    for i, a in enumerate(tracks):
        for j, b in enumerate(tracks):
            gap = first[b][0] - last[a][0]
            if a == b or gap <= 0 or gap > max_gap:
                continue
            L = max(length[a], length[b], 1.0)
            d = np.linalg.norm(first[b][2:4] - last[a][2:4]) / L
            cos = float(embs[a] @ embs[b])
            if d <= min(reach, slack + speed * gap) and max(length[a], length[b]) <= size_ratio * min(length[a], length[b]) and cos >= min_cos:
                cost[i, j] = d / (slack + speed * gap) + (1 - cos) + gap / max_gap
    rename = {tid: tid for tid in tracks}
    for i, j in zip(*linear_sum_assignment(cost)):
        if cost[i, j] < FAR:
            rename[tracks[j]] = tracks[i]
    for tid in tracks:                                    # follow chains to their first track
        root = tid
        while rename[root] != root:
            root = rename[root]
        rename[tid] = root
    return rename
