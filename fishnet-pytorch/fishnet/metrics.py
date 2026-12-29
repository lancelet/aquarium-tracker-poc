"""Scores against ground truth.

A fish is `wanted` if the network is asked to find it (fishnet.data.asked_for): some of it is seen, it is not tiny
and not nearly all hidden. Other fish with seen pixels are `spare`: finding one is not an error and missing one is
not either. A found fish matches a true one when its centre is within `reach` of the true centre of mass, a
quarter of the fish's size (the diagonal of its full outline's box), at least 8 pixels.

Motion has two parts. `from last frame` is where each pixel was one frame ago, which the network can see, having
watched that frame. `to next frame` is where it will be, which is a forecast from the motion so far.
"""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from . import config as C


def reach_of(size):
    return np.maximum(8.0, 0.25 * np.asarray(size, np.float64))


def pair_up(pred_xy, true_xy, reach):
    """One-to-one pairs (i, j) with |pred i - true j| <= reach[j], as many as possible and then as close as possible."""
    if len(pred_xy) == 0 or len(true_xy) == 0:
        return []
    d = np.linalg.norm(np.asarray(pred_xy, np.float64)[:, None] - np.asarray(true_xy, np.float64)[None], axis=2)
    cost = np.where(d <= np.asarray(reach)[None], d, 1e6)
    return [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 1e6]


def truth_of(tab, t, K):
    """The true fish of frame t from a sequence's tables (points already in pixel-index coordinates)."""
    present = tab["present"][t, :K]
    wanted = np.array([bool(present[k]) and not tab["unscored"][t, k] and tab["occlusion"][t, k] <= 0.85 and tab["com_vis"][t, k] != C.COM_OUT
                       for k in range(K)])
    return {"present": present, "wanted": wanted, "com": tab["com"][t, :K], "size": tab["size"][t, :K], "kpt": tab["kpt"][t, :K],
            "length_mm": tab["length_mm"][:K], "sex": tab["sex"][:K]}


class Frames:
    """Adds up the per-frame scores of one or more sequences."""

    def __init__(self):
        self.n = dict(tp=0, fp=0, fn=0, inter=0, union=0, pq_tp=0, pq_fp=0, pq_fn=0)
        self.iou, self.pq_iou, self.err, self.kpt, self.kpt_px, self.len_err, self.sex_ok = [], [], [], [], [], [], []
        self.step_next, self.step_last, self.per_frame = [], [], []
        self.flow = dict(fwd=[0.0, 0], bwd=[0.0, 0], fwd_moving=[0.0, 0], bwd_moving=[0.0, 0], zero=[0.0, 0])

    @torch.no_grad()
    def add(self, fish, label, out, truth, ids, flags, flow=None, next_com=None, last_com=None):
        """fish, label: from decode. out: the network's outputs for the frame. truth: truth_of(). ids, flags (H, W) and
        flow (H, W, 4) or None: the packed ground truth as tensors on the device. next_com, last_com: the true centres
        one frame on and one frame back."""
        K = len(truth["present"])
        xy = fish["xy"].numpy()
        w = np.nonzero(truth["wanted"])[0]
        pairs = pair_up(xy, truth["com"][w], reach_of(truth["size"][w]))
        matched_pred = {i for i, _ in pairs}
        # a found fish that is not one of the wanted ones is excused if it sits on a spare fish
        H, W = ids.shape
        spare = 0
        for i in range(len(xy)):
            if i in matched_pred:
                continue
            x, y = int(round(float(xy[i, 0]))), int(round(float(xy[i, 1])))
            k = int(ids[min(max(y, 0), H - 1), min(max(x, 0), W - 1)]) - 1
            near = [j for j in range(K) if truth["present"][j] and not truth["wanted"][j]
                    and np.linalg.norm(xy[i] - truth["com"][j]) <= reach_of(truth["size"][j])]
            if (k >= 0 and not truth["wanted"][k]) or near:
                spare += 1
        self.n["tp"] += len(pairs)
        self.n["fp"] += len(xy) - len(pairs) - spare
        self.n["fn"] += len(w) - len(pairs)
        self.per_frame.append((len(pairs), len(xy) - len(pairs) - spare, len(w) - len(pairs)))

        keep = (flags & C.IGNORE) == 0
        pf, tf = (label > 0) & keep, (ids > 0) & keep
        self.n["inter"] += int((pf & tf).sum())
        self.n["union"] += int((pf | tf).sum())

        n = len(xy)
        both = torch.bincount((label * (K + 1) + ids.long()).flatten(), minlength=(n + 1) * (K + 1)).view(n + 1, K + 1).cpu().numpy().astype(np.float64)
        area_p, area_t = both.sum(1), both.sum(0)
        iou = both / np.maximum(area_p[:, None] + area_t[None] - both, 1)
        for i, j in pairs:
            k = w[j]
            self.iou.append(iou[i + 1, k + 1])
            self.err.append(float(np.linalg.norm(xy[i] - truth["com"][k])))
            size = max(float(truth["size"][k]), 1.0)
            kp = truth["kpt"][k]
            seen = kp[:, 2] == 2
            e = np.linalg.norm(fish["kpt"][i].numpy() - kp[:, :2], axis=1)
            self.kpt += [(int(q), float(e[q] / size)) for q in np.nonzero(seen)[0]]
            self.kpt_px += [float(v) for v in e[seen]]
            self.len_err.append(abs(float(np.exp(fish["attr"][i, 0])) * C.LENGTH_REF_MM - float(truth["length_mm"][k])))
            self.sex_ok.append(float((fish["attr"][i, 1] > 0) == bool(truth["sex"][k])))
            for other, mine, store in ((next_com, fish["fwd"], self.step_next), (last_com, fish["bwd"], self.step_last)):
                if other is not None:
                    step = other[k] - truth["com"][k]
                    store.append((float(np.linalg.norm(mine[i].numpy() - step)), float(np.linalg.norm(step))))
        # panoptic quality over the fish: masks paired at IoU > 0.5
        wanted_cols = [k + 1 for k in w]
        used = set()
        for i in range(1, n + 1):
            j = int(iou[i, 1:].argmax()) + 1 if K else 0
            if j and iou[i, j] > 0.5:
                if j in wanted_cols:
                    self.n["pq_tp"] += 1
                    self.pq_iou.append(iou[i, j])
                    used.add(j)
            elif not (j and not truth["wanted"][j - 1] and both[i, j] > 0.5 * area_p[i]):
                self.n["pq_fp"] += 1
        self.n["pq_fn"] += len([j for j in wanted_cols if j not in used])

        if flow is not None:
            pred = out["flow"][0].float().repeat_interleave(2, 1).repeat_interleave(2, 2).permute(1, 2, 0)[:flow.shape[0], :flow.shape[1]] * C.FLOW_SCALE
            for name, bit, sl in (("fwd", C.FWD, slice(0, 2)), ("bwd", C.BWD, slice(2, 4))):
                m = (flags & bit) != 0
                if m.any():
                    e = (pred[..., sl][m] - flow[..., sl][m]).norm(dim=1)
                    speed = flow[..., sl][m].norm(dim=1)
                    mv = speed > 2
                    for key, total, count in ((name, e.sum(), m.sum()), (name + "_moving", e[mv].sum(), mv.sum())) + ((("zero", speed.sum(), m.sum()),) if name == "bwd" else ()):
                        self.flow[key][0] += float(total)
                        self.flow[key][1] += int(count)

    def summary(self):
        n = self.n
        ratio = lambda a, b: float(a) / b if b else float("nan")
        p, r = ratio(n["tp"], n["tp"] + n["fp"]), ratio(n["tp"], n["tp"] + n["fn"])
        kp = np.array([e for _, e in self.kpt]) if self.kpt else np.zeros(0)
        which = np.array([q for q, _ in self.kpt]) if self.kpt else np.zeros(0, int)
        nxt, lst = (np.array(s) if s else np.zeros((0, 2)) for s in (self.step_next, self.step_last))
        mean = lambda a: float(np.mean(a)) if len(a) else float("nan")
        thirds = []
        for part in np.array_split(np.array(self.per_frame).reshape(-1, 3), 3):
            tp, fp, fn = part.sum(0) if len(part) else (0, 0, 0)
            thirds.append(ratio(2 * tp, 2 * tp + fp + fn))
        return {
            "fish_wanted": n["tp"] + n["fn"], "precision": p, "recall": r, "f1": ratio(2 * p * r, p + r), "f1_by_third_of_the_frames": thirds,
            "centre_error_px_median": float(np.median(self.err)) if self.err else float("nan"), "centre_error_px_mean": mean(self.err),
            "fish_pixels_iou": ratio(n["inter"], n["union"]),
            "mask_iou_of_found_mean": mean(self.iou), "mask_iou_over_0.5": mean(np.array(self.iou) > 0.5), "mask_iou_over_0.75": mean(np.array(self.iou) > 0.75),
            "panoptic_quality": ratio(float(np.sum(self.pq_iou)), n["pq_tp"] + 0.5 * n["pq_fp"] + 0.5 * n["pq_fn"]),
            "keypoint_error_px_median": float(np.median(self.kpt_px)) if self.kpt_px else float("nan"),
            "keypoints_within_0.1_size": mean(kp < 0.1), "keypoints_within_0.05_size": mean(kp < 0.05),
            "keypoints_within_0.1_size_each": {C.KEYPOINTS[q]: mean(kp[which == q] < 0.1) for q in range(len(C.KEYPOINTS))},
            "length_error_mm_mean": mean(self.len_err), "sex_accuracy": mean(self.sex_ok),
            "motion_from_last_frame_error_px": ratio(*self.flow["bwd"]), "motion_from_last_frame_error_px_where_moving": ratio(*self.flow["bwd_moving"]),
            "motion_to_next_frame_error_px": ratio(*self.flow["fwd"]), "motion_to_next_frame_error_px_where_moving": ratio(*self.flow["fwd_moving"]),
            "motion_error_px_if_predicting_none": ratio(*self.flow["zero"]),
            "centre_step_from_last_frame_error_px": mean(lst[:, 0]), "centre_step_to_next_frame_error_px": mean(nxt[:, 0]), "centre_step_px": mean(lst[:, 1]),
        }


def tracking(pred, truth):
    """pred: per frame, a list of (track, x, y). truth: per frame, a list of (fish, x, y, reach, wanted).
    Returns MOTA, IDF1 and the counts behind them. Found fish paired with a spare true fish are set aside."""
    fn = fp = switches = total = 0
    last, covered, life = {}, {}, {}
    pairs_count, n_pred, n_true = {}, 0, 0
    for P, G in zip(pred, truth):
        pxy = np.array([[x, y] for _, x, y in P], np.float64).reshape(-1, 2)
        gxy = np.array([[x, y] for _, x, y, _, _ in G], np.float64).reshape(-1, 2)
        reach = np.array([r for *_, r, _ in G], np.float64)
        want = np.array([wd for *_, wd in G], bool)
        m = pair_up(pxy, gxy, reach) if len(P) and len(G) else []
        # keep last frame's pairing where it still holds, as CLEAR MOT asks
        if m:
            d = np.linalg.norm(pxy[:, None] - gxy[None], axis=2)
            fixed, fi, fj = [], set(), set()
            held = sorted((d[i, j], i, j) for i, (pid, _, _) in enumerate(P) for j, (gid, *_) in enumerate(G) if last.get(gid) == pid and d[i, j] <= reach[j])
            for _, i, j in held:
                if i not in fi and j not in fj:
                    fixed.append((i, j)), fi.add(i), fj.add(j)
            rest_i, rest_j = [i for i in range(len(P)) if i not in fi], [j for j in range(len(G)) if j not in fj]
            rest = pair_up(pxy[rest_i], gxy[rest_j], reach[rest_j]) if rest_i and rest_j else []
            m = fixed + [(rest_i[i], rest_j[j]) for i, j in rest]
        spare_pred = {i for i, j in m if not want[j]}
        good = [(i, j) for i, j in m if want[j]]
        total += int(want.sum())
        fn += int(want.sum()) - len(good)
        fp += len(P) - len(good) - len(spare_pred)
        n_pred += len(P) - len(spare_pred)
        n_true += int(want.sum())
        for j, g in enumerate(G):
            if want[j]:
                life[g[0]] = life.get(g[0], 0) + 1
        for i, j in good:
            pid, gid = P[i][0], G[j][0]
            if gid in last and last[gid] != pid:
                switches += 1
            last[gid] = pid
            covered[gid] = covered.get(gid, 0) + 1
            pairs_count[(gid, pid)] = pairs_count.get((gid, pid), 0) + 1
    gids, pids = sorted({g for g, _ in pairs_count}), sorted({p for _, p in pairs_count})
    idtp = 0
    if gids and pids:
        M = np.zeros((len(gids), len(pids)))
        for (g, p), c in pairs_count.items():
            M[gids.index(g), pids.index(p)] = c
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    ratio = lambda a, b: float(a) / b if b else float("nan")
    return {"mota": 1 - ratio(fn + fp + switches, total), "idf1": ratio(2 * idtp, n_pred + n_true), "identity_switches": switches,
            "missed": fn, "false": fp, "true_fish_frames": total, "true_tracks": len(life), "predicted_tracks": len({p for fr in pred for p, _, _ in fr}),
            "mostly_tracked": ratio(sum(1 for g in life if covered.get(g, 0) >= 0.8 * life[g]), len(life)),
            "mostly_lost": ratio(sum(1 for g in life if covered.get(g, 0) < 0.2 * life[g]), len(life))}
