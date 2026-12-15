# globe.py: a snow globe in ASCII. Every character cell fires a ray into a small 3D scene.
# run it: pip install numpy && python globe.py   (Ctrl+C to quit)
import numpy as np

RAMP = " .'`,:;-~=+*ox%#&@"                  # dimmest to brightest
COLS, ROWS, CELL = 150, 82, 0.55             # a character is 0.55 as wide as it is tall
VIEW, LOOK, PITCH = 2.4, 0.76, 0.22           # world height on screen, its centre, camera tilt
G, R, IOR = np.array([0.0, 0.62, 0.0]), 0.7, 1.18   # the globe: centre, radius, water inside
FLOOR, TABLE, BASE_TOP = 0.10, -0.22, 0.02
KEY = np.array([-0.55, 0.75, 0.45]) / np.linalg.norm([-0.55, 0.75, 0.45])  # moonlight
STAR = np.array([0.0, 0.9, 0.0])
TIERS, ORNAMENTS, BULBS, FLAKES = 4, 16, 40, 120
PAL = np.array([[1.0, .22, .28], [1.0, .76, .28], [.40, .78, 1.0], [.92, .42, 1.0]])
GIFTS = [(-0.19, 0.10, 0.05, 0), (0.17, -0.04, 0.045, 1), (0.07, 0.21, 0.035, 2)]  # x, z, size, colour

def rays(cols=COLS, rows=ROWS):
    # one ray per cell, parallel, tilted down so we see the snow floor from above
    u = (np.arange(cols) + 0.5 - cols / 2) / rows * CELL * VIEW
    v = LOOK + VIEW / 2 - (np.arange(rows) + 0.5) / rows * VIEW
    u, v = np.meshgrid(u, v)
    fwd = np.array([0, -np.sin(PITCH), -np.cos(PITCH)])
    up = np.array([0, np.cos(PITCH), -np.sin(PITCH)])
    o = u[..., None] * [1.0, 0, 0] + v[..., None] * up - fwd * 3
    return o, np.broadcast_to(fwd, o.shape).copy()

def noise(p, f=1.0):
    x, y, z = p[..., 0] * f, p[..., 1] * f, p[..., 2] * f
    return (np.sin(x * 7.1 + y * 3.3) * np.sin(y * 5.7 - z * 4.1) + np.sin(z * 6.3 + x * 2.9)) / 4 + 0.5

def sphere(o, d):
    # distance along each ray to the glass, going in and coming out (nan: it misses)
    oc = o - G
    b = (oc * d).sum(-1)
    h = b * b - (oc * oc).sum(-1) + R * R
    h = np.where(h > 0, np.sqrt(np.abs(h)), np.nan)
    return -b - h, -b + h

def room(d):
    # what the glass reflects: one small window up and to the left, with a bar across it
    x, y = d[..., 0] + 0.74, d[..., 1] - 0.6
    win = np.exp(-(x / 0.08) ** 8 - (y / 0.15) ** 8) * (np.abs(y) > 0.02)
    return win[..., None] * [0.8, 0.92, 1.0]

def glass(o, d, t_in):
    p = o + d * t_in[..., None]
    n = (p - G) / R
    cos = np.clip(-(n * d).sum(-1), 0, 1)
    fres = 0.04 + 0.96 * (1 - cos) ** 5                    # edges reflect, the middle lets light in
    refl = d + 2 * cos[..., None] * n
    glint = np.maximum((refl * KEY).sum(-1), 0) ** 180 * 3
    rim = np.exp(-((cos - 0.3) / 0.13) ** 2) * np.maximum(n @ [-0.62, 0.66, 0.42], 0) ** 2   # a crescent of light
    col = room(refl) * 0.7 + (0.45 * fres + glint + 0.9 * rim)[..., None] * [0.7, 0.85, 1.0]
    k = 1 / IOR                                            # bend into the water (Snell)
    bent = k * d + (k * cos - np.sqrt(np.maximum(1 - k * k * (1 - cos ** 2), 0)))[..., None] * n
    return p, bent, col, fres

def stand(p):
    # the wooden stand: a short cone section under the glass
    r = np.hypot(p[..., 0], p[..., 2])
    y = np.clip((p[..., 1] - TABLE) / (BASE_TOP - TABLE), 0, 1)
    side = (r - (0.66 - 0.14 * y)) * 0.97
    return np.maximum(side, np.maximum(p[..., 1] - BASE_TOP, TABLE - p[..., 1]))

def tree(p, t, grow=1.0):
    # stacked cones; each tier's edge is cut into branches that droop at the tips
    a = np.arctan2(p[..., 2], p[..., 0]) + t * 0.35       # it turns slowly
    r = np.hypot(p[..., 0], p[..., 2])
    d = np.maximum(r - 0.03, np.abs(p[..., 1] - FLOOR - 0.06) - 0.06)   # trunk
    for k in range(TIERS):
        g = np.clip(grow * TIERS - k, 0, 1)
        if g <= 0:
            break
        y0, h = FLOOR + 0.1 + k * 0.15, 0.3 - k * 0.035
        u = np.clip((p[..., 1] - y0) / h, 0, 1)
        w = (0.33 - k * 0.06) * g * (1 - u) * (1 + 0.1 * np.cos(a * (7 + k)) * (1 - u) ** 0.5)
        droop = 0.05 * (r / 0.33) ** 2
        d = np.minimum(d, np.maximum((r - w) * 0.8, np.maximum(y0 - droop - p[..., 1], p[..., 1] - y0 - h * g)))
    return d

def ornaments(t):
    # baubles on a spiral round the tree, sitting just outside the branches
    s = (np.arange(ORNAMENTS) + 0.5) / ORNAMENTS
    k = np.minimum((s * TIERS).astype(int), TIERS - 1)
    u = 0.15 + 0.6 * ((s * TIERS) % 1)
    y = FLOOR + 0.1 + k * 0.15 + u * (0.3 - k * 0.035) * 0.75
    w = (0.33 - k * 0.06) * (1 - u * 0.75) + 0.022
    a = s * 23.0 - t * 0.35
    return np.stack([w * np.cos(a), y, w * np.sin(a)], -1)

def bulbs(t):
    # fairy lights on a tighter spiral, tucked into the branches
    s = (np.arange(BULBS) + 0.5) / BULBS
    k = np.minimum((s * TIERS).astype(int), TIERS - 1)
    u = (s * TIERS) % 1
    y = FLOOR + 0.1 + k * 0.15 + u * (0.3 - k * 0.035) * 0.9
    w = (0.33 - k * 0.06) * (1 - u * 0.9) + 0.004
    a = s * 37.0 - t * 0.35
    return np.stack([w * np.cos(a), y, w * np.sin(a)], -1)

def scene(p, t, st):
    # distance to the nearest thing inside the globe, and which thing it is
    ground = p[..., 1] - FLOOR - 0.02 * np.sin(p[..., 0] * 11) * np.cos(p[..., 2] * 9) \
        - 0.05 * np.exp(-(p[..., 0] ** 2 + p[..., 2] ** 2) / 0.03)
    ds = [ground + (1 - st["ground"]) * 9, tree(p, t, st["grow"])]
    for x, z, s, c in GIFTS[: st["gifts"]]:
        q = np.abs(p - [x, FLOOR + s + 0.01, z]) - s
        ds.append(np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0))
    orn = ornaments(t)[: st["ornaments"]]
    if len(orn):
        ds.append(np.min(np.linalg.norm(p[..., None, :] - orn, axis=-1), -1) - 0.045)
    ds = np.stack(ds)
    return ds.min(0), ds.argmin(0)

def march(o, d, f, tmax, steps=64):
    # sphere tracing: step each ray forward by the distance to the nearest surface
    t = np.zeros(o.shape[:-1])
    for _ in range(steps):
        dist = f(o + d * t[..., None])
        t = np.where(np.abs(dist) < 0.002, t, t + dist * 0.9)
    return np.where(t < tmax, t, np.nan)

def normal(f, p, e=0.004):
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]]) * e
    n = sum(kk * f(p + kk)[..., None] for kk in k)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)

def shade_stand(p, d):
    # dark wood with a polished gold band, lit by the moon and by the globe above it
    n = normal(stand, p)
    band = np.abs(p[:, 1] - (TABLE + 0.16)) < 0.022
    wood = np.array([0.6, 0.3, 0.13]) * (0.6 + 0.5 * noise(p * [3, 40, 3]))[:, None]
    col = np.where(band[:, None], [1.0, 0.78, 0.35], wood)
    lit = 0.35 + 0.8 * np.maximum(n @ KEY, 0) + 0.4 * np.maximum(n[:, 1], 0)
    spec = np.maximum((d - 2 * (d * n).sum(-1)[:, None] * n) @ KEY, 0) ** 30 * band
    return col * lit[:, None] + spec[:, None] * 0.8

def shade_inside(p, d, t, st):
    f = lambda q: scene(q, t, st)[0]
    n, mat = normal(f, p), scene(p, t, st)[1]
    col = np.where((mat == 0)[:, None], [0.85, 0.92, 1.0], [0.14, 0.85, 0.40])    # snow, needles
    col[(mat == 1) & (p[:, 1] < FLOOR + 0.12) & (np.hypot(p[:, 0], p[:, 2]) < 0.04)] = [0.5, 0.3, 0.15]
    for i, (x, z, s, c) in enumerate(GIFTS[: st["gifts"]]):
        col[mat == 2 + i] = PAL[c]
    ball = mat == 2 + st["gifts"]                         # the baubles come after the gifts
    if ball.any():
        col[ball] = PAL[np.argmin(np.linalg.norm(p[ball][:, None] - ornaments(t)[: st["ornaments"]], axis=-1), -1) % 4]
    col = col * np.where(mat == 1, 0.9 + 0.14 * noise(p, 20), 1.0)[:, None]
    frost = (mat == 1) & (n[:, 1] > 0.55) & (noise(p, 14) > 0.62) & (st["lit"] > 0.5)   # snow on the tips
    col[frost] = [0.9, 0.95, 1.0]
    ao = 0.55 + 0.45 * np.clip(f(p + n * 0.04) / 0.04, 0, 1)
    warm = STAR - p                                       # the star lights the tree from above
    warm_l = np.maximum((n * warm).sum(-1), 0) / (np.linalg.norm(warm, axis=-1) * (1 + 10 * (warm ** 2).sum(-1)))
    light = 0.5 + st["lit"] * ((0.08 + 1.35 * np.maximum(n @ KEY, 0)) * ao + ball * 0.5 - 0.5)
    out = col * light[:, None] * [0.8, 0.9, 1.0] + (warm_l * st["star"] * 0.5)[:, None] * [1, 0.7, 0.35]
    refl = d - 2 * (d * n).sum(-1)[:, None] * n
    shiny = (ball + (mat == 0) * (noise(p, 60) > 0.86) * 0.8) * st["lit"]   # baubles, snow sparkle
    return out + (np.maximum(refl @ KEY, 0) ** 40 * shiny)[:, None]

def fairy(p, t, n_on):
    # each light is its own bright dot and lights the branches round it
    rng = np.random.default_rng(3)
    bp = bulbs(t)[:n_on]
    tw = (0.6 + 0.4 * np.sin(t * rng.uniform(1.5, 3.5, BULBS) + rng.uniform(0, 6.28, BULBS)))[:n_on]
    glow = np.exp(-(np.linalg.norm(p[:, None] - bp, axis=-1) / 0.045) ** 2) * tw
    return glow @ (PAL[np.arange(n_on) % 4] * 0.3 + [0.7, 0.6, 0.35]) * 1.3

def star_light(p0, bent, depth):
    # the star shines through the glass: how close each bent ray passes to it
    v = STAR - p0
    along = (v * bent).sum(-1)
    off = v - along[:, None] * bent
    r, ang = np.linalg.norm(off, axis=-1), np.arctan2(off[:, 0], off[:, 1])
    tip = 0.035 + 0.15 * np.abs(np.cos(2 * ang)) ** 40 + 0.06 * np.abs(np.sin(2 * ang)) ** 40   # a sparkle
    star = (np.clip((tip - r) / 0.01, 0, 1) * 2.0 + np.exp(-r / 0.05) * 0.5) * (along < depth)
    return star[:, None] * [1.0, 0.8, 0.4]

def flakes(t, shake):
    # snow swirls round the globe after a shake, then drifts down and settles
    rng = np.random.default_rng(11)
    a0, r0 = rng.uniform(0, 6.28, FLAKES), np.sqrt(rng.uniform(0.02, 1, FLAKES)) * 0.82 * R
    y0, spin, fall = rng.uniform(-0.3, 0.75, FLAKES) * R, rng.uniform(1.5, 3.5, FLAKES), rng.uniform(0.03, 0.07, FLAKES)
    s = max(t - shake, 0.0)
    e = np.exp(-s / 2.5)                                  # the swirl dies away
    a = a0 + spin * 2.5 * (1 - e) + 0.15 * t
    y = np.maximum(G[1] + y0 * (0.6 + 0.4 * e) + 0.25 * e * np.sin(a * 2) - fall * s, FLOOR + 0.03)
    r = np.minimum(r0, np.sqrt(np.maximum(R ** 2 - (y - G[1]) ** 2, 0)) * 0.95)
    return np.stack([r * np.cos(a), y, r * np.sin(a)], -1)

def snow_light(p0, bent, depth, fp):
    # a flake shows where a ray passes close to it, unless something nearer is in the way
    v = fp[None] - p0[:, None]
    along = (v * bent[:, None]).sum(-1)
    miss = np.linalg.norm(v - along[..., None] * bent[:, None], axis=-1)
    seen = (along > 0) & (along < depth[:, None])
    return (np.exp(-(miss / 0.013) ** 2) * seen).sum(-1).clip(0, 1.0)[:, None] * [0.9, 0.95, 1.0]

def frame(t, st):
    o, d = rays(COLS, ROWS)
    c, s = np.cos(st["tilt"]), np.sin(st["tilt"])         # the globe rocks on the table when shaken
    rock = lambda v: np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c, v[..., 2]], -1)
    o2, d2 = rock(o - [0, TABLE, 0]) + [0, TABLE, 0], rock(d)
    t_tab = (TABLE - o[..., 1]) / d[..., 1]                # the table, lit by the globe
    q = o + d * t_tab[..., None]
    rgb = (np.exp(-(q[..., 0] ** 2 + q[..., 2] ** 2) / 0.6) * 0.22 * st["base"])[..., None] * [1.0, 0.62, 0.35]
    t_in, t_out = sphere(o2, d2)
    hit_g = ~np.isnan(t_in) & st["glass"]
    t_st = march(o2, d2, stand, np.where(hit_g, t_in, t_tab)) if st["base"] else np.full(t_in.shape, np.nan)
    on = ~np.isnan(t_st)
    if on.any():
        rgb[on] = shade_stand(o2[on] + d2[on] * t_st[on][:, None], d2[on]) * st["base"]
    gl = hit_g & ~on
    if gl.any():
        p0, bent, gcol, fres = glass(o2[gl], d2[gl], t_in[gl])
        inside = np.zeros(p0.shape) + [0.05, 0.09, 0.13] * st["glass"]   # the water has a faint blue light
        far = (t_out[gl] - t_in[gl]) * 1.05
        th = march(p0 + bent * 0.002, bent, lambda q: scene(q, t, st)[0], far) if st["ground"] else far * np.nan
        hit = ~np.isnan(th)
        if hit.any():
            p = p0[hit] + bent[hit] * th[hit][:, None]
            inside[hit] = shade_inside(p, bent[hit], t, st)
            if st["bulbs"]:
                inside[hit] += fairy(p, t, st["bulbs"])
        depth = np.where(hit, th, 9.0)
        if st["star"]:
            inside += star_light(p0, bent, depth) * st["star"]
        if st["flakes"]:
            inside += snow_light(p0, bent, depth, flakes(t, st["shake"])[: st["flakes"]])
        rgb[gl] = inside * (1 - fres)[:, None] * [0.92, 0.97, 1.0] + gcol * st["glass_lit"]
    lum = np.clip(rgb @ [0.3, 0.55, 0.15], 0, 1)
    lum = np.where(lum < 0.07, 0, lum)                     # too dim to draw: leave the cell empty
    chars = np.minimum((lum ** 0.75 * len(RAMP)).astype(int), len(RAMP) - 1)
    return chars, lum, np.clip(rgb / np.maximum(rgb.max(-1), 1e-3)[..., None], 0, 1)


# ---- play it in the terminal ----
def show(chars, lum, rgb):
    rows = []
    for y in range(chars.shape[0]):
        line, last = [], None
        for x in range(chars.shape[1]):
            if chars[y, x] == 0:
                line.append(" "); continue
            c = tuple((rgb[y, x] * (0.25 + 0.75 * lum[y, x]) * 255).astype(int))
            if c != last:
                line.append("\x1b[38;2;%d;%d;%dm" % c); last = c
            line.append(RAMP[chars[y, x]])
        rows.append("".join(line))
    return "\x1b[H" + "\x1b[0m\n".join(rows) + "\x1b[0m"

if __name__ == "__main__":
    import os, sys, time
    size = os.get_terminal_size()
    COLS = min(size.columns, 150)
    ROWS = min(size.lines - 1, int(COLS * 82 / 150))
    COLS = min(COLS, int(ROWS * 150 / 82))
    FULL = dict(lit=1.0, glass=True, glass_lit=1.0, base=1.0, ground=1.0, grow=1.0, gifts=3, ornaments=ORNAMENTS,
                bulbs=BULBS, star=1.0, flakes=FLAKES, shake=0.0, tilt=0.0)
    sys.stdout.write("\x1b[?25l\x1b[2J")
    start = time.time()
    try:
        while True:
            t = time.time() - start
            FULL["shake"] = t - t % 8                     # shake it every 8 seconds
            s = t - FULL["shake"]
            FULL["tilt"] = 0.07 * np.sin(s * 9.0) * np.exp(-s * 1.6)
            sys.stdout.write(show(*frame(t, FULL)))
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\n")
