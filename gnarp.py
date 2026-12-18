# gnarp.py: gnarp gnarp, the green alien cat meme, as glowing ASCII: a map of letters, then colour poured in
# run it: pip install numpy && python gnarp.py   (Ctrl+C to quit). gnarp.txt sits next to it.
from pathlib import Path
import numpy as np

COLS, ROWS = 120, 66                          # the character grid
RAMP = " .',:;*ox%#&@"                        # faintest to densest
GLYPHS = RAMP                                 # the letters the screen can draw
LIME = np.array([0.55, 1.0, 0.2])             # alien green
SUN = np.array([0.85, 1.0, 0.45])             # where the light hits his fur
ROOM = np.array([0.95, 0.9, 0.88])            # the warm room behind him
GREY = np.array([0.6, 0.65, 0.6])             # letters before any colour

def grid(cols=COLS, rows=ROWS):
    # every cell's column and row
    return np.meshgrid(np.arange(cols), np.arange(rows))

def read_map(path=Path(__file__).with_name("gnarp.txt")):
    # the cat drawn in letters, 66 rows of 120, one letter per cell
    lines = path.read_text().split("\n")[:ROWS]
    lines += [""] * (ROWS - len(lines))
    return np.array([[RAMP.index(c) for c in line.ljust(COLS)[:COLS]] for line in lines])

def light(chars):
    # how bright each letter glows: denser letters glow brighter
    return (chars + 0.5) / len(RAMP) * (chars > 0)

def neighbours(cells):
    # every cell touching one of these cells, up, down, left or right
    n = cells.copy()
    n[1:] |= cells[:-1]
    n[:-1] |= cells[1:]
    n[:, 1:] |= cells[:, :-1]
    n[:, :-1] |= cells[:, 1:]
    return n

def flood(start, open_cells):
    # a paint bucket: spread out from start through open cells, one step at a time;
    # each cell gets the step the paint reached it on (-1 if it never does)
    steps = np.full(start.shape, -1)
    wet, k = start & open_cells, 0
    while True:
        steps[wet & (steps < 0)] = k
        wider = neighbours(wet) & open_cells
        if (wider == wet).all():
            return steps
        wet, k = wider, k + 1

def find_room(chars):
    # the room is every faint letter you can reach from the edge of the picture
    edge = np.zeros(chars.shape, bool)
    edge[[0, -1]] = True
    edge[:, [0, -1]] = True
    return flood(edge, chars <= 3)

def fill_cat(room):
    # pour lime in at his nose and let it spread until it meets the room
    nose = np.zeros(room.shape, bool)
    nose[ROWS * 2 // 3, COLS // 2] = True
    return flood(nose, room < 0)

def shimmer(t):
    # a slow ripple of brightness, so the fur looks alive
    x, y = grid()
    return 0.9 + 0.2 * (np.sin(x * 0.7 + y * 0.3 + t * 1.3) * np.sin(y * 0.9 - x * 0.2 - t) + 1) / 2

CHARS = read_map()
LEVEL = light(CHARS)
ROOM_STEP = find_room(CHARS)
CAT_STEP = fill_cat(ROOM_STEP)

def frame(t, st):
    # what's on screen once the code has run up to each step
    x, y = grid()
    chars = np.where(y < st["map"] * ROWS, CHARS, 0)              # the map lands row by row
    flat = 0.45 * (chars > 0)
    level = flat + (LEVEL - flat) * st["lit"] * (chars > 0)        # then each letter gets its glow
    level = level * shimmer(t) ** st["alive"]
    rgb = np.ones((ROWS, COLS, 3)) * GREY
    room = (ROOM_STEP >= 0) & (ROOM_STEP <= st["room"] * ROOM_STEP.max())
    cat = (CAT_STEP >= 0) & (CAT_STEP <= st["fill"] * CAT_STEP.max())
    rgb[room] = ROOM
    rgb[cat] = (LIME + (SUN - LIME) * LEVEL[..., None] ** 2)[cat]   # brighter fur turns sunny
    return chars, np.clip(level, 0, 1), rgb


# ---- play it in the terminal ----
def stage(t):
    # how far each step has got, t seconds in: the map lands, it lights up, the room fills, then the lime pours
    ramp = lambda a, b: min(max((t - a) / (b - a), 0.0), 1.0)
    return dict(map=ramp(0, 2), lit=ramp(2, 3), room=ramp(3, 4.5), fill=ramp(4.5, 7), alive=ramp(7, 8))

def show(chars, level, rgb, cols, rows):
    # pick the cells that fit the window, then colour each letter by its glow
    ys = (np.arange(rows) * ROWS / rows).astype(int)
    xs = (np.arange(cols) * COLS / cols).astype(int)
    out = []
    for y in ys:
        line, last = [], None
        for x in xs:
            if chars[y, x] == 0:
                line.append(" "); continue
            c = tuple((rgb[y, x] * (0.3 + 0.7 * level[y, x]) * 255).astype(int))
            if c != last:
                line.append("\x1b[38;2;%d;%d;%dm" % c); last = c
            line.append(GLYPHS[chars[y, x]])
        out.append("".join(line))
    return "\x1b[H" + "\x1b[0m\n".join(out) + "\x1b[0m"

if __name__ == "__main__":
    import os, sys, time
    size = os.get_terminal_size()
    cols = min(size.columns, COLS)
    rows = min(size.lines - 1, int(cols * ROWS / COLS))
    cols = min(cols, int(rows * COLS / ROWS))
    sys.stdout.write("\x1b[?25l\x1b[2J")
    start = time.time()
    try:
        while True:
            t = time.time() - start
            sys.stdout.write(show(*frame(t, stage(t)), cols, rows))
            sys.stdout.flush()
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\n")
