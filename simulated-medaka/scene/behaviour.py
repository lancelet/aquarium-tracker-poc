"""How the synthetic medaka move: a stochastic burst-and-glide swimmer for a small shoal in a tub.

Pure numpy (no bpy): `simulate` returns, for every fish and frame, where the fish is, which way it points and
the values of the skeleton's controls (body wave, steady bend, fins, a bite). generate.py writes those as
keyframes; real/compare.py measures the result with the same instrument as the real footage.

The model, per fish:
  - Swimming is a series of bouts. A bout is a short push of the tail (a burst, 0.1-0.4 s) that adds speed and
    turns the fish, followed by a glide in which drag slows it, until the next bout. Hovering is the limit of
    weak, rare bouts with the pectoral fins sculling.
  - A fish is in one of three moods that set how strong and how frequent its bouts are: hover, cruise, dart.
    Moods change at random (a dart is brief and can be set off by a neighbour's dart).
  - Each bout's turn is chosen from the fish's wishes at that moment: keep going with a random wander, steer
    away from walls, floor and surface, steer away from fish closer than about a body length, and loosely toward
    and along with those a few lengths away.
  - Depth follows a slowly wandering preferred depth; now and then a fish rises to the surface and bites, which
    also starts a ring on the water.

The numbers in PARAMS were set from classical tracking of the sample footage (real/measure_real.py:
speed in body lengths a second, turning, straightness, spacing); see data/study/real_stats.json.
Lengths are metres, time seconds, angles radians; x, y horizontal, z up with the water surface at z = 0.
"""
import math

import numpy as np

MODEL_SL = 0.03564            # standard length of the model as built (m)
MODEL_TL = 0.0432             # snout to tail tip
PIVOT = 0.30                  # the simulated point of a fish lies this fraction of SL behind the snout

PARAMS = dict(
    # moods: bout interval (s, mean), burst speed gain (body lengths/s, median and log-sd), turn sd (rad),
    # and mean time spent in the mood (s)
    hover=dict(interval=1.1, gain=0.45, gain_sd=0.5, turn_sd=0.55, dwell=5.0),
    cruise=dict(interval=0.55, gain=1.6, gain_sd=0.45, turn_sd=0.32, dwell=7.0),
    dart=dict(interval=0.22, gain=7.0, gain_sd=0.35, turn_sd=0.9, dwell=0.5),
    mood_start=(0.45, 0.55, 0.0),              # chance of starting in hover, cruise, dart
    after_hover=(0.0, 0.93, 0.07), after_cruise=(0.90, 0.0, 0.10), after_dart=(0.25, 0.75, 0.0),
    startle_radius_bl=2.5, startle_chance=0.35,
    drag_tau=0.55,                              # s: speed falls by 1/e in a glide (plus the quadratic term below)
    drag_quad=0.10,                             # extra drag at speed, per (body length/s)
    burst_time=(0.12, 0.30),                    # s: how long the push of a bout lasts
    wander_sd=0.35,                             # rad per bout
    wall_margin=0.035, wall_gain=2.2,           # m from a wall where steering away begins; how hard
    # the shoal keeps loosely to the part of the tub the camera sees (in the footage the fish gather under the
    # phone; and fish that never enter the picture cost as much to render as those that do): half-size x, y (m)
    # of that region about the camera's foot, and how hard a fish outside it steers back
    home=(0.085, 0.055), home_gain=1.3,
    cover_sparse=0.25, cover_dense=0.55, cover_gain=3.0,      # plant growth (0..1): skirted and slowing above the first, no-go above the second
    avoid_bl=1.1, avoid_gain=1.6, attract_bl=(2.0, 6.0), attract_gain=0.18, align_gain=0.25,
    depth_pref=(0.015, 0.22), depth_pref_shape=2.2,   # m below the surface: range, and skew toward the top
    depth_tau=6.0, depth_wander=0.03, depth_gain=1.2,
    feed_rate=0.012,                            # surface bites per fish per second
    tail_beat_hz=(3.0, 2.2),                    # tail beats/s: at rest in a bout, plus this much per body length/s
    stride=0.55,                                # body lengths gained per tail beat when pushing hard
    bend_gain=3.4, bend_max=11.0,               # degrees of bend per joint per (body length/s^2 of push)^0.5, and its cap
    turn_bend=18.0,                             # degrees of whole-spine bend per rad/s of turning ... capped at 65
)


# A fish as a solid for keeping fish apart: a stick from snout to tail tip, this far round it (in standard lengths)
REACH = dict(tail=1.22, wide=0.13, deep=0.14)


def _stick_gaps(a0, a1, b0, b1):
    """Least distance in the plane between sticks a0-a1 and b0-b1, and a unit direction from b to a: (pairs,), (pairs, 2)."""
    def point_to(p, q0, q1):
        d = q1 - q0
        t = np.clip(((p - q0) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12), 0, 1)
        return p - (q0 + t[:, None] * d)
    best = np.stack([point_to(a0, b0, b1), point_to(a1, b0, b1), -point_to(b0, a0, a1), -point_to(b1, a0, a1)], 1)
    dist = np.linalg.norm(best, axis=-1)
    j = dist.argmin(1)
    v, gap = best[np.arange(len(j)), j], dist[np.arange(len(j)), j]

    def side(p, q0, q1):
        return (q1[:, 0] - q0[:, 0]) * (p[:, 1] - q0[:, 1]) - (q1[:, 1] - q0[:, 1]) * (p[:, 0] - q0[:, 0])
    cross = (side(a0, b0, b1) * side(a1, b0, b1) < 0) & (side(b0, a0, a1) * side(b1, a0, a1) < 0)
    mid = 0.5 * (a0 + a1) - 0.5 * (b0 + b1)
    v = np.where(cross[:, None], mid, v)
    return np.where(cross, 0.0, gap), v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def too_close(pos, yaw, L, margin=1.0):
    """Pairs of fish whose bodies would share space: overlapping in the plane and not one clear above the other.
    pos (n, 3), yaw (n,), L (n,). Returns (i, j, gap in the plane, wanted gap, |dz|, wanted |dz|, direction j to i)."""
    n = len(L)
    i, j = np.triu_indices(n, 1)
    d = np.stack([np.cos(yaw), np.sin(yaw)], 1)
    head, tail = pos[:, :2] + d * (PIVOT * L)[:, None], pos[:, :2] - d * ((REACH["tail"] - PIVOT) * L)[:, None]
    gap, way = _stick_gaps(head[i], tail[i], head[j], tail[j])
    wide, deep = margin * REACH["wide"] * (L[i] + L[j]), margin * REACH["deep"] * (L[i] + L[j])
    dz = np.abs(pos[i, 2] - pos[j, 2])
    bad = (gap < wide) & (dz < deep)
    return i[bad], j[bad], gap[bad], wide[bad], dz[bad], deep[bad], way[bad]


def intersections(sim, margin=0.8):
    """How many (pair, frame)s of a finished simulation have two fish sharing space, by the same test a little relaxed."""
    return int(sum(len(too_close(sim["pos"][:, f], sim["yaw"][:, f], sim["lengths"], margin)[0]) for f in range(sim["pos"].shape[1])))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def make_tank(scene_params):
    """The space fish may use, from the setting's parameters (scene.PARAMS)."""
    P = scene_params
    return {"half": (P["tub_size"][0] / 2 - 0.012, P["tub_size"][1] / 2 - 0.012), "centre": P["tub_centre"],
            "depth": P["tub_depth"], "pot": (*P["pot_centre"], P["pot_radius"], P["pot_rim_width"], P["pot_rim_z"],
                                              P["pot_rim_z"] - P["pot_soil_drop"])}


def floor_z(tank, x, y):
    """Height of the lowest water a fish can occupy at x, y."""
    px, py, R, w, zr, zs = tank["pot"]
    r = np.hypot(x - px, y - py)
    inside = r < R - w - 0.008
    on_rim = (r < R + 0.006) & ~inside
    return np.where(inside, zs + 0.014, np.where(on_rim, zr + 0.010, -tank["depth"] + 0.02))


def cover_at(tank, x, y, z=None):
    """How dense the plant growth is where a fish at (x, y, z) is seen from the camera, 0..1, and the direction in
    which it thins fastest (unit vector or zero). tank["cover"] = {"x0", "y0", "step", "depths" (m below the surface),
    "maps" (one per depth, rows along y)}: made by the scene generator from the photograph; absent = none."""
    c = tank.get("cover")
    if not c:
        return 0.0, np.zeros(2)
    if "_a" not in c:
        c["_a"] = np.asarray(c["maps"], float)
    k = 0 if z is None else int(np.argmin(np.abs(np.asarray(c["depths"]) + z)))
    m = c["_a"][k]
    j, i = (x - c["x0"]) / c["step"], (y - c["y0"]) / c["step"]

    def at(ii, jj):
        return m[int(min(max(ii, 0), m.shape[0] - 1)), int(min(max(jj, 0), m.shape[1] - 1))]
    v = at(round(i), round(j))
    g = np.array([at(round(i), round(j) + 2) - at(round(i), round(j) - 2), at(round(i) + 2, round(j)) - at(round(i) - 2, round(j))])
    n = np.linalg.norm(g)
    return float(v), (-g / n if n > 1e-6 else np.zeros(2))


def simulate(n_fish, n_frames, fps, tank, lengths, seed=0, params=None, warmup_s=20.0, sub=2, view_half=None):
    """Run the shoal. lengths: standard length of each fish (m).

    view_half: (hx, hy) half-size of the region the camera sees at the surface; fish start anywhere in the tub.
    Returns a dict of arrays, first axis fish, second axis frame:
      pos (.., 3) the pivot point, yaw, pitch, roll, speed (m/s), and a dict `ctl` of skeleton controls, plus
      `rings`: surface touches as (x, y, time s).
    """
    Q = dict(PARAMS)
    Q.update(params or {})
    rng = np.random.default_rng(seed)
    dt = 1.0 / (fps * sub)
    n_warm = int(warmup_s * fps * sub)
    steps = n_warm + n_frames * sub
    L = np.asarray(lengths, float)
    hx, hy = tank["half"]
    cx, cy = tank["centre"]
    moods = ("hover", "cruise", "dart")

    sx, sy = (min(hx, Q["home"][0] * 1.3), min(hy, Q["home"][1] * 1.3)) if Q["home"] else (hx, hy)
    pos = np.stack([cx + rng.uniform(-sx, sx, n_fish), cy + rng.uniform(-sy, sy, n_fish), np.zeros(n_fish)], 1)
    for i in range(n_fish):                     # nobody starts inside the plants
        for _try in range(200):
            if cover_at(tank, pos[i, 0], pos[i, 1], pos[i, 2])[0] < Q["cover_sparse"]:
                break
            pos[i, :2] = cx + rng.uniform(-sx, sx), cy + rng.uniform(-sy, sy)
    lo, hi = Q["depth_pref"]
    zhome = -(lo + (hi - lo) * rng.uniform(0, 1, n_fish) ** Q["depth_pref_shape"])     # each fish's usual depth
    zpref = zhome.copy()
    pos[:, 2] = np.maximum(zpref, floor_z(tank, pos[:, 0], pos[:, 1]) + 0.005)
    yaw = rng.uniform(-math.pi, math.pi, n_fish)
    speed = np.zeros(n_fish)                    # m/s along the heading
    vz = np.zeros(n_fish)
    mood = rng.choice(3, n_fish, p=Q["mood_start"])
    mood_left = rng.exponential([Q[moods[m]]["dwell"] for m in mood])
    next_bout = rng.exponential(0.5, n_fish)
    push_left = np.zeros(n_fish)                # s of the current burst still to run
    push_acc = np.zeros(n_fish)                 # m/s^2 while it runs
    turn_left = np.zeros(n_fish)                # rad still to turn in this bout
    turn_rate = np.zeros(n_fish)
    phase = rng.uniform(0, 1, n_fish)           # tail beat phase, cycles
    pec_phase = rng.uniform(0, 1, n_fish)
    pec_twist0 = rng.uniform(-70, -45, n_fish)   # deg: the fins lie flat like wings (the footage's fish hold them so)
    pec_sweep0 = rng.uniform(15, 60, n_fish)     # deg out from the body when hovering or slow
    pec_spread0 = rng.uniform(0.0, 0.8, n_fish)
    # the tail fin is a soft sheet: it lags the beat and lies over to one side, so from above it shows as a fan
    tail_twist_amp, tail_twist_set = rng.uniform(15, 70, n_fish), rng.normal(0, 18, n_fish)
    pec_wander = rng.uniform(0, 6.28, (2, n_fish))
    feed = np.zeros(n_fish)                     # >0: rising to bite; counts down after the bite
    feeding = np.zeros(n_fish, bool)
    bend = np.zeros(n_fish)                     # smoothed controls
    tbend = np.zeros(n_fish)
    yawrate_s = np.zeros(n_fish)
    rings = []

    keys = ("swim_bend_deg", "swim_phase", "turn_deg", "pec_beat_deg", "pec_phase", "pec_sweep_L_deg", "pec_sweep_R_deg",
            "pec_twist_L_deg", "pec_twist_R_deg",
            "pec_spread", "dorsal_fold", "anal_fold", "fin_wave_deg", "caudal_spread", "pelvic_spread_deg", "eat", "tail_twist_deg",
            "head_lift_deg", "breath_depth")
    out = {"pos": np.zeros((n_fish, n_frames, 3)), "yaw": np.zeros((n_fish, n_frames)), "pitch": np.zeros((n_fish, n_frames)),
           "roll": np.zeros((n_fish, n_frames)), "speed": np.zeros((n_fish, n_frames)), "mood": np.zeros((n_fish, n_frames), int),
           "ctl": {k: np.zeros((n_fish, n_frames)) for k in keys}}
    eat = np.zeros(n_fish)
    pitch = np.zeros(n_fish)

    for step in range(steps):
        t = (step - n_warm) * dt
        # ---- moods
        mood_left -= dt
        for i in np.nonzero(mood_left <= 0)[0]:
            was = mood[i]
            mood[i] = rng.choice(3, p=Q["after_" + moods[was]])
            mood_left[i] = rng.exponential(Q[moods[mood[i]]]["dwell"])
            if mood[i] == 2:                                    # a dart can set off the neighbours
                d = np.hypot(*(pos[:, :2] - pos[i, :2]).T) / L[i]
                for j in np.nonzero((d < Q["startle_radius_bl"]) & (d > 0))[0]:
                    if mood[j] != 2 and rng.uniform() < Q["startle_chance"]:
                        mood[j], mood_left[j] = 2, rng.exponential(Q["dart"]["dwell"])
                        next_bout[j] = min(next_bout[j], rng.uniform(0.02, 0.10))
                next_bout[i] = min(next_bout[i], 0.03)
        # ---- bouts
        next_bout -= dt
        for i in np.nonzero(next_bout <= 0)[0]:
            M = Q[moods[mood[i]]]
            next_bout[i] = rng.gamma(2.2, M["interval"] / 2.2)
            # where it would like to head
            want = np.array([math.cos(yaw[i]), math.sin(yaw[i])])
            steer = np.zeros(2)
            m = Q["wall_margin"] + 0.6 * L[i]
            for axis, half, c in ((0, hx, cx), (1, hy, cy)):
                off = pos[i, axis] - c
                if half - abs(off) < m:
                    steer[axis] -= np.sign(off) * Q["wall_gain"] * (1 - max(half - abs(off), 0) / m)
            if Q["home"]:
                for axis in (0, 1):
                    off = pos[i, axis] - tank.get("home_centre", (0.0, 0.0))[axis]
                    if abs(off) > Q["home"][axis]:
                        steer[axis] -= np.sign(off) * Q["home_gain"] * min(1.0, (abs(off) - Q["home"][axis]) / 0.04)
            cv, away = cover_at(tank, pos[i, 0] + 0.5 * L[i] * want[0], pos[i, 1] + 0.5 * L[i] * want[1], pos[i, 2])
            if cv > Q["cover_sparse"]:                           # plants ahead: turn toward thinner growth, hard if dense
                steer += away * Q["cover_gain"] * min(1.0, (cv - Q["cover_sparse"]) / max(Q["cover_dense"] - Q["cover_sparse"], 1e-6)) ** 0.5
            d = pos[:, :2] - pos[i, :2]
            dist = np.hypot(d[:, 0], d[:, 1]) + 1e-9
            dz = np.abs(pos[:, 2] - pos[i, 2])
            near = (dist < Q["avoid_bl"] * L[i]) & (dz < 0.6 * L[i]) & (np.arange(n_fish) != i)
            if near.any():
                steer -= Q["avoid_gain"] * (d[near] / dist[near, None] * (1 - dist[near, None] / (Q["avoid_bl"] * L[i]))).sum(0)
            a0, a1 = Q["attract_bl"]
            far = (dist > a0 * L[i]) & (dist < a1 * L[i])
            if far.any() and mood[i] != 2:
                steer += Q["attract_gain"] * (d[far] / dist[far, None]).mean(0)
                steer += Q["align_gain"] * np.stack([np.cos(yaw[far]), np.sin(yaw[far])], 1).mean(0) * (speed[far].mean() / (L[i] + 1e-9) > 0.5)
            want = want + steer
            target = math.atan2(want[1], want[0]) + rng.normal(0, M["turn_sd"] if rng.uniform() < 0.8 else 2.2 * M["turn_sd"])
            dpsi = _wrap(target - yaw[i])
            gain = L[i] * M["gain"] * math.exp(rng.normal(0, M["gain_sd"]))
            if feeding[i]:
                gain *= 0.4
            T = rng.uniform(*Q["burst_time"]) * (0.7 if mood[i] == 2 else 1.0)
            push_left[i], push_acc[i] = T, gain / T
            turn_left[i] = dpsi
            turn_rate[i] = dpsi / (T * 1.3)
        # ---- motion
        pushing = push_left > 0
        acc = np.where(pushing, push_acc, 0.0)
        bl_s = speed / L
        speed += dt * (acc - speed / Q["drag_tau"] * (1 + Q["drag_quad"] * bl_s))
        speed = np.maximum(speed, 0)
        push_left -= dt
        turning = np.abs(turn_left) > 1e-3
        dyaw = np.where(turning, np.clip(turn_rate * dt, -np.abs(turn_left), np.abs(turn_left)), 0.0)
        turn_left -= dyaw
        # walls are hard: a fish heading into one is turned along it
        yaw = yaw + dyaw
        if tank.get("cover"):
            for i in range(n_fish):
                cv, away = cover_at(tank, pos[i, 0], pos[i, 1], pos[i, 2])
                if cv > Q["cover_sparse"]:                       # in the growth: slowed, and eased out of the dense part
                    k = min(1.0, (cv - Q["cover_sparse"]) / max(Q["cover_dense"] - Q["cover_sparse"], 1e-6))
                    speed[i] *= 1 - min(0.9, 3.0 * k * dt)
                    pos[i, :2] += away * 0.05 * k * dt
        vx, vy = speed * np.cos(yaw), speed * np.sin(yaw)
        pos[:, 0] += vx * dt
        pos[:, 1] += vy * dt
        for axis, half, c in ((0, hx, cx), (1, hy, cy)):
            over = np.abs(pos[:, axis] - c) > half
            if over.any():
                pos[over, axis] = c + np.sign(pos[over, axis] - c) * half
                # heading is corrected by steering at the next bout, which is brought forward
                next_bout[over] = np.minimum(next_bout[over], 0.05)
        # ---- depth
        zpref += dt * (zhome - zpref) / 25.0 + math.sqrt(dt) * Q["depth_wander"] / math.sqrt(Q["depth_tau"]) * rng.normal(size=n_fish)
        zpref = np.clip(zpref, -hi, -lo)
        start = (~feeding) & (rng.uniform(size=n_fish) < Q["feed_rate"] * dt) & (pos[:, 2] > -0.10)
        feeding |= start
        feed[start] = 0.0
        ztarget = np.where(feeding, -0.004, zpref)
        fl = floor_z(tank, pos[:, 0], pos[:, 1]) + 0.3 * L
        ztarget = np.maximum(ztarget, fl)
        vz += dt * (Q["depth_gain"] * (ztarget - pos[:, 2]) * np.where(feeding, 6.0, 1.0) - vz) / 0.5
        vz = np.clip(vz, -0.04, 0.05)
        pos[:, 2] = np.clip(pos[:, 2] + vz * dt, fl - 0.3 * L + 0.004, -0.0035)
        # ---- no two fish in the same place: where they overlap in the plane one goes over the other, the upper one
        # up and the lower one down; where there is no room for that (the floor, the surface) they are moved apart
        for _ in range(4):
            pi, pj, gap, wide, dz, deep, way = too_close(pos, yaw, L)
            if not len(pi):
                break
            for a, b, g, w, z, dp, u in zip(pi, pj, gap, wide, dz, deep, way):
                up, down = (a, b) if pos[a, 2] >= pos[b, 2] else (b, a)
                need = 0.5 * (dp - z) + 1e-4
                pos[up, 2] += need
                pos[down, 2] -= need
                for k in (up, down):
                    pos[k, 2] = min(max(pos[k, 2], fl[k] - 0.3 * L[k] + 0.004), -0.0035)
                if abs(pos[up, 2] - pos[down, 2]) < dp:
                    pos[a, :2] += u * 0.5 * (w - g + 1e-4)
                    pos[b, :2] -= u * 0.5 * (w - g + 1e-4)
            zpref = np.clip(np.where(np.isin(np.arange(n_fish), np.concatenate([pi, pj])), pos[:, 2], zpref), -hi, -lo)
        at_top = feeding & (pos[:, 2] > -0.007)
        for i in np.nonzero(at_top & (feed == 0))[0]:
            feed[i] = 0.6                                       # s: the bite and the turn away
            if t >= -1.0:
                nose = pos[i, :2] + PIVOT * L[i] * np.array([math.cos(yaw[i]), math.sin(yaw[i])])
                rings.append((float(nose[0]), float(nose[1]), float(t + 0.08)))
        biting = feed > 0
        feed[biting] -= dt
        done = biting & (feed <= 0)
        feeding[done] = False
        feed[done] = 0.0
        eat_target = np.where(biting & (feed > 0.42), 1.0, 0.0)
        eat += (eat_target - eat) * min(1.0, dt / 0.03)
        # ---- body: tail wave follows the push; a steady bend follows the turning; fins follow the mood
        bl_s = speed / L
        freq = np.where(pushing, Q["tail_beat_hz"][0] + Q["tail_beat_hz"][1] * np.maximum(bl_s, 0.3), 2.0)
        phase += freq * dt
        target_bend = np.where(pushing, np.minimum(Q["bend_max"], Q["bend_gain"] * np.sqrt(push_acc / L)), 0.25 + 0.15 * (mood == 0))
        bend += (target_bend - bend) * min(1.0, dt / 0.05)
        yawrate_s += (dyaw / dt - yawrate_s) * min(1.0, dt / 0.06)
        tbend = np.clip(Q["turn_bend"] * yawrate_s / np.maximum(1.0, 0.25 * np.abs(yawrate_s)), -65, 65)
        target_pitch = np.arctan2(vz, np.maximum(speed, 0.01)) * 0.5 + np.where(feeding, 0.25, 0.0)
        pitch += (np.clip(target_pitch, -0.3, 0.4) - pitch) * min(1.0, dt / 0.25)
        hovering = bl_s < 0.6
        pec_phase += np.where(hovering, 4.5, 2.0) * dt

        if step >= n_warm and (step - n_warm) % sub == 0:
            f = (step - n_warm) // sub
            out["pos"][:, f] = pos
            out["yaw"][:, f] = yaw
            out["pitch"][:, f] = pitch
            out["roll"][:, f] = np.clip(-0.06 * yawrate_s, -0.3, 0.3)
            out["speed"][:, f] = speed
            out["mood"][:, f] = mood
            c = out["ctl"]
            glide = np.clip((bl_s - 0.5) / 1.5, 0, 1)            # 0 hovering .. 1 travelling
            c["swim_bend_deg"][:, f] = bend
            c["swim_phase"][:, f] = phase
            c["turn_deg"][:, f] = tbend
            c["pec_beat_deg"][:, f] = 15 * (1 - glide)
            c["pec_phase"][:, f] = pec_phase
            inside = np.clip(yawrate_s / 3.0, -1, 1)             # the fin on the inside of a turn swings out
            fold = np.clip((bl_s - 2.5) / 2.0, 0, 1)             # held out except in fast bursts
            sw = pec_sweep0 * (1 - 0.75 * fold) + 5 * np.sin(0.9 * t + pec_wander[0])
            c["pec_sweep_L_deg"][:, f] = sw + 12 * np.maximum(inside, 0)
            c["pec_sweep_R_deg"][:, f] = sw + 12 * np.maximum(-inside, 0)
            c["pec_twist_L_deg"][:, f] = pec_twist0 + 6 * np.sin(1.3 * t + pec_wander[1])
            c["pec_twist_R_deg"][:, f] = pec_twist0 + 6 * np.sin(1.3 * t + pec_wander[1] + 0.8)
            c["pec_spread"][:, f] = pec_spread0 * (1 - 0.7 * fold)
            c["dorsal_fold"][:, f] = 0.1 + 0.45 * glide
            c["anal_fold"][:, f] = 0.45 * glide
            c["fin_wave_deg"][:, f] = 7 + 7 * glide
            c["caudal_spread"][:, f] = 0.45 - 0.35 * glide + 0.5 * np.clip(np.abs(inside), 0, 1)
            c["tail_twist_deg"][:, f] = np.clip(tail_twist_set + tail_twist_amp * np.clip(bend / 4.0, 0.25, 1.0) * np.cos(2 * math.pi * (phase - 1.0))
                                                + 25 * np.clip(tbend / 30.0, -1, 1), -80, 80)
            c["pelvic_spread_deg"][:, f] = 5 - 20 * glide
            c["eat"][:, f] = eat
            c["head_lift_deg"][:, f] = 6 * np.clip(feeding * 1.0, 0, 1) * (pos[:, 2] > -0.02)
            c["breath_depth"][:, f] = 0.4 + 0.3 * (mood == 2)
    out["rings"] = rings
    out["lengths"] = L
    return out


def body_points(pos, yaw, pitch, length):
    """Snout and tail-base positions of a straight fish from its pivot, heading and standard length: (.., 3) each."""
    d = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)], -1)
    return pos + d * (PIVOT * length)[..., None], pos - d * ((1 - PIVOT) * length)[..., None]
