"""The DeepGeneFinder dog: a pixel-art sprite that walks along the predict progress bar.

Frames are 30 x 20 pixels; :func:`to_cells` packs two pixel rows into one text line with the half-block
characters, so a frame is 10 lines of 30 cells.

Poses: ``walk`` (4-step trot, diagonal leg pairs together; the tail swings) and ``look`` (head turned to the
viewer: the far ear and far eye come into view; wags and blinks).
"""

from __future__ import annotations

W, H = 30, 20

# o outline, s/S shadow / far legs, k fur, h glossy highlight; I/J inner ear; e/w eye, glint; N/n nose;
# m mouth; t/T/u tongue; p/P collar, b buckle; l/L/d bandana.
PALETTE = {
    "o": "#0c0b13",
    "S": "#1a1925",
    "s": "#1f1d2b",
    "k": "#2c2a3b",
    "h": "#524c72",
    "I": "#9a5a5e",
    "J": "#d08f8c",
    "e": "#2a140c",
    "w": "#fff8f0",
    "n": "#08070c",
    "N": "#5b5675",
    "m": "#3a0f1e",
    "t": "#f58aa4",
    "T": "#ffbfd0",
    "u": "#cf5f7d",
    "p": "#f2b3c3",
    "P": "#c78697",
    "b": "#dedbe8",
    "l": "#b49cf5",
    "L": "#8b70dc",
    "d": "#f4eeff",
}

UPPER = (  # rows 0-13 walking: head in profile, neck, body, tail
    "......................hh......",
    "...h.................hkkh.....",
    "..hk................hkIkS.....",
    "..hk...............hkkIkhh....",
    "..hko..............kkkkhkkh...",
    "...kko............hkkkkwkkkhhN",
    "....kko..........hkkkkkekkkkkn",
    ".....kko.........hppkkkkkkkkkn",
    "......khhhhhhhhhhkkppskkmmmmmo",
    ".....hkkkkkkkkkkkkkkpbsooTtoo.",
    "....okkkkkkkkkkkkkkklPl..ut...",
    "....okkkkkkkkkkkkkkklldl......",
    "....oskkkkkkkkkkkkkkklLl......",
    ".....osskkoooooosskk.lL.......",
)

UPPER_LOOK = (  # rows 0-13 looking at the viewer
    "......................hh..hhh.",
    "...h.................hkkhhkkkh",
    "..hk................hIJkSkJIkS",
    "..hk...............hkIJkhkJIo.",
    "..hko..............kkkkhkkhkh.",
    "...kko............hkkkkwkkwhhN",
    "....kko..........hkkkkkekkekkn",
    ".....kko.........hppkkkkkkkkkn",
    "......khhhhhhhhhhkkppskmmmmmmo",
    ".....hkkkkkkkkkkkkkkpbsooTtoo.",
    "....okkkkkkkkkkkkkkklPl..ut...",
    "....okkkkkkkkkkkkkkklldl......",
    "....oskkkkkkkkkkkkkkklLl......",
    ".....osskkoooooosskk.lL.......",
)

TAIL_WAG = {  # tail tip swung forward (rows 1-4, columns 0-5)
    1: "....h",
    2: "...hk",
    3: "..hko",
    4: "..hko",
}

# Legs, rows 14-19: column offset from the hip per row; the last entry is the paw (3 px). Lifted: 5 rows.
HIP = {"near_hind": 6, "far_hind": 9, "far_front": 15, "near_front": 18}
SHAPE = {
    "back": (0, -1, -1, -2, -2, -3),
    "vertical": (0, 0, 0, 0, 0, 0),
    "forward": (0, 1, 1, 2, 2, 3),
    "lifted": (0, 0, 1, 1, 2),
    "stand": (0, 0, -1, -1, -1, -1),
}
GAIT = {  # trot: (near hind, far front) and (far hind, near front) move together
    "stand": {"near_hind": "stand", "far_hind": "vertical", "far_front": "vertical", "near_front": "vertical"},
    0: {"near_hind": "back", "far_front": "back", "far_hind": "forward", "near_front": "forward"},
    1: {"near_hind": "lifted", "far_front": "lifted", "far_hind": "vertical", "near_front": "vertical"},
    2: {"near_hind": "forward", "far_front": "forward", "far_hind": "back", "near_front": "back"},
    3: {"near_hind": "vertical", "far_front": "vertical", "far_hind": "lifted", "near_front": "lifted"},
}
WALK_STEPS = 4


def compose(step: int | str = "stand", look: bool = False, blink: bool = False, wag: bool = False) -> list[str]:
    """One frame as H strings of W palette keys ('.' = transparent)."""
    g = [list(r) for r in (UPPER_LOOK if look else UPPER)] + [list("." * W) for _ in range(H - len(UPPER))]
    if wag:
        for y in range(1, 5):
            g[y][0:6] = list("......")
        for y, r in TAIL_WAG.items():
            for x, ch in enumerate(r):
                if ch != ".":
                    g[y][x] = ch
    for leg in ("far_hind", "far_front", "near_hind", "near_front"):  # far legs first: near legs overlap them
        cols = [HIP[leg] + dx for dx in SHAPE[GAIT[step][leg]]]
        ch = "S" if leg.startswith("far") else "k"
        for i, x in enumerate(cols):
            y = len(UPPER) + i
            if i == len(cols) - 1:
                g[y][x : x + 3] = list("ooo")
            else:
                g[y][x : x + 2] = [ch, ch]
    if blink:
        g = [[{"w": "k", "e": "o"}.get(c, c) for c in r] for r in g]
    return ["".join(r) for r in g]


def to_cells(rows: list[str]) -> list[list[tuple[str, str | None, str | None]]]:
    """Pack pixel rows two at a time into text cells: (char, foreground hex, background hex)."""
    lines = []
    for y in range(0, len(rows), 2):
        line = []
        for top, bot in zip(rows[y], rows[y + 1] if y + 1 < len(rows) else "." * len(rows[y])):
            a, b = PALETTE.get(top), PALETTE.get(bot)
            if a is None and b is None:
                line.append((" ", None, None))
            elif a == b:
                line.append(("\u2588", a, None))
            elif b is None:
                line.append(("\u2580", a, None))
            elif a is None:
                line.append(("\u2584", b, None))
            else:
                line.append(("\u2580", a, b))
        lines.append(line)
    return lines
