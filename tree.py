# tree.py: a glowing ASCII christmas tree, drawn one character cell at a time
# run it: pip install numpy && python tree.py   (Ctrl+C to quit)
import numpy as np

RAMP = " .:-=+*#%@"                      # dimmest to brightest; bulbs are o and O
COLS, ROWS, CELL = 116, 64, 0.55         # a character is 0.55 as wide as it is tall
TOP, SPAN = 1.78, 1.88                   # world height at the top row, and how much the rows cover
TIERS, BULBS, TURNS = 5, 80, 5.5
GREEN, TRUNK = np.array([0.20, 1.00, 0.60]), np.array([0.55, 0.32, 0.16])
GOLD = np.array([1.00, 0.82, 0.35])
BULB = np.array([[1.0, 0.35, 0.35], [1.0, 0.78, 0.30], [0.40, 0.85, 1.0], [1.0, 0.95, 0.85]])

def grid(cols=COLS, rows=ROWS):
    # every cell's centre in world units: x across, y up from the ground
    x = (np.arange(cols) + 0.5 - cols / 2) / rows * CELL * SPAN
    y = TOP - (np.arange(rows) + 0.5) / rows * SPAN
    return np.meshgrid(x, y)

def noise(x, y, seed=0.0):
    # cheap smooth noise: a few sines at odd angles
    return (np.sin(x * 37.1 + y * 11.3 + seed) + np.sin(x * 13.7 - y * 41.9 + seed * 2)
            + np.sin((x + y) * 23.3 - seed)) / 6 + 0.5

def trunk(x, y):
    inside = (np.abs(x) < 0.055) & (y > -0.07) & (y < 0.07)
    bark = 0.45 + 0.25 * noise(x * 3, y * 9, 4.0)
    return inside * bark

def half_width(y, k):
    # tier k: starts lower and wider, each one overlaps the one below
    base = 0.04 + k * 0.165
    h = 0.30 - k * 0.025
    u = np.clip((y - base) / h, 0, 1)
    w = (0.62 - k * 0.10) * (1 - u) ** 0.85
    return np.where((y >= base) & (y <= base + h), w, -1.0)

def branches(x, y, t, grow=1.0):
    lum = np.zeros_like(x)
    sway = 0.012 * np.sin(t * 0.9 + y * 3)            # the top moves a little more
    for k in range(TIERS):
        g = np.clip(grow * TIERS - k, 0, 1)             # tiers grow in from the bottom
        if g <= 0:
            break
        hw = half_width(y, k) * g
        dx = np.abs(x - sway * y)
        edge = np.clip((hw - dx) / 0.03, 0, 1)          # soft edge, so the outline glows
        needles = 0.55 + 0.45 * noise(x, y * 1.7, k)    # texture inside the tier
        lit = 0.65 + 0.35 * np.clip(-(x - sway * y) / (hw + 1e-3), -1, 1)  # light from the left
        droop = 1 - 0.5 * np.clip((y - (0.04 + k * 0.165)) / 0.05, 0, 1) * (dx > hw * 0.8)
        lum = np.maximum(lum, edge * needles * lit * droop)
    return lum

def star(x, y, t, on=1.0):
    sx, sy = x, y - 1.0
    r, a = np.hypot(sx, sy), np.arctan2(sx, sy)
    tip = 0.11 * (0.42 + 0.58 * np.abs(np.cos(2.5 * a)) ** 6)   # five sharp points
    core = np.clip((tip - r) / 0.015, 0, 1)
    halo = np.exp(-r / 0.04) * 0.55 * (0.85 + 0.15 * np.sin(t * 3))
    return on * np.maximum(core, halo)

def garland():
    # bulbs on a spiral round the cone, bottom to top
    s = (np.arange(BULBS) + 0.5) / BULBS
    y = 0.07 + s * 0.86
    th = s * TURNS * 2 * np.pi
    hw = np.max([half_width(y, k) for k in range(TIERS)], axis=0)   # the tree's outline
    return 0.8 * hw * np.sin(th), y, np.cos(th)          # x, y, how much it faces us

def lights(x, y, t, lit=BULBS):
    lum, spill = np.zeros_like(x), np.zeros(x.shape + (3,))
    col = np.zeros(x.shape + (3,))
    bx, by, face = garland()
    for i in range(int(lit)):
        if face[i] < -0.35:
            continue                                     # round the back of the tree
        tw = 0.6 + 0.4 * np.sin(t * (2.1 + i % 5 * 0.37) + i * 1.7)
        d = np.hypot(x - bx[i], y - by[i])
        b = np.exp(-(d / 0.036) ** 2) * tw * (0.55 + 0.45 * face[i])
        lum = np.maximum(lum, b)
        col += b[..., None] * BULB[i % 4]
        spill += (np.exp(-(d / 0.07) ** 2) * tw)[..., None] * BULB[i % 4]   # it lights the needles round it
    return lum, col, spill

def snow(x, y, t, flakes=140):
    rng = np.random.default_rng(7)
    fx, sp, ph = rng.uniform(-1, 1, flakes), rng.uniform(0.04, 0.09, flakes), rng.uniform(0, TOP + 0.3, flakes)
    lum = np.zeros_like(x)
    for i in range(flakes):
        fy = TOP - (t * sp[i] + ph[i]) % (TOP + 0.3)
        wob = fx[i] + 0.02 * np.sin(t * 1.3 + i)
        lum = np.maximum(lum, 0.3 * np.exp(-(np.hypot((x - wob) / 1.1, y - fy) / 0.011) ** 2))
    return lum

def frame(t, grow=1.0, star_on=1.0, lit=BULBS, falling=1.0):
    x, y = grid(COLS, ROWS)
    tr, tree = trunk(x, y), branches(x, y, t, grow)
    st = star(x, y, t, star_on)
    bulb, bcol, spill = lights(x, y, t, lit)
    fl = snow(x, y, t) * falling
    lum = np.maximum.reduce([tr, tree, st, bulb, fl])
    needles = tree[..., None] * (GREEN + 0.5 * np.minimum(spill, 1.0))
    rgb = tr[..., None] * TRUNK + needles + st[..., None] * GOLD + bcol + fl[..., None]
    rgb = rgb / np.maximum(rgb.max(axis=-1), 1e-3)[..., None]   # pure colour per cell; brightness is lum
    lum = np.where(lum < 0.07, 0, lum)                   # too dim to draw: leave the cell empty
    chars = np.minimum((lum * len(RAMP)).astype(int), len(RAMP) - 1)
    chars = np.where(bulb > 0.45, len(RAMP), chars)      # bulbs get their own letters
    chars = np.where(bulb > 0.75, len(RAMP) + 1, chars)
    return chars, lum, np.clip(rgb, 0, 1)


# ---- play it in the terminal ----
LETTERS = RAMP + "oO"

def show(chars, lum, rgb):
    rows = []
    for y in range(chars.shape[0]):
        line, last = [], None
        for x in range(chars.shape[1]):
            if chars[y, x] == 0:
                line.append(" "); continue
            c = tuple((rgb[y, x] * (0.35 + 0.65 * lum[y, x]) * 255).astype(int))
            if c != last:
                line.append("\x1b[38;2;%d;%d;%dm" % c); last = c
            line.append(LETTERS[chars[y, x]])
        rows.append("".join(line))
    return "\x1b[H" + "\x1b[0m\n".join(rows) + "\x1b[0m"

if __name__ == "__main__":
    import os, sys, time
    size = os.get_terminal_size()
    COLS = min(size.columns, 116)
    ROWS = min(size.lines - 1, int(COLS * 64 / 116))
    COLS = min(COLS, int(ROWS * 116 / 64))
    sys.stdout.write("\x1b[?25l\x1b[2J")
    start = time.time()
    try:
        while True:
            sys.stdout.write(show(*frame(time.time() - start)))
            sys.stdout.flush()
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\n")
