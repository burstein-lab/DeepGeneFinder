"""``gene-finder predict``'s progress display: ``fudge`` (the default: Fudge, the DeepGeneFinder dog, walks along the
bar), ``normal`` (the bar alone) or ``blank`` (no bar).

The bar measures input bytes. Off a terminal the display is ``blank``; ``-q`` prints only warnings and errors.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import sys
import time
from collections import deque

from gene_finder.utils import dog_sprite as dog

MODES = ("fudge", "normal", "blank")
PURPLE = "#8b5cf6"
LABEL = "Predicting"
BAR_WIDTH = 40
REFRESH_PER_SECOND = 8
TICK_SECONDS = 0.08  # animation clock: a trot step every 2 ticks, a tail swing every 4
STALL_SECONDS = 1.5
SPEED_WINDOW_SECONDS = 30.0  # the remaining-time estimate uses the progress of the last 30 s (as rich's Progress)
# Below this the bar line wraps or Fudge does not fit: draw the plain bar instead.
MIN_COLUMNS = 100
MIN_LINES = dog.H // 2 + 4


def resolve_mode(requested: str, stream=None, quiet: bool = False) -> str:
    """The display to use: ``requested`` on an interactive terminal, else what the terminal supports."""
    if quiet or requested == "blank":
        return "blank"
    stream = sys.stderr if stream is None else stream
    try:
        tty = stream.isatty()
    except (AttributeError, ValueError, OSError):  # no isatty / a closed stream
        tty = False
    if not tty or os.environ.get("TERM") == "dumb":
        return "blank"
    if requested == "fudge":
        size = shutil.get_terminal_size(fallback=(80, 24))
        if os.environ.get("NO_COLOR") or size.columns < MIN_COLUMNS or size.lines < MIN_LINES:
            return "normal"
    return requested


def _sprite_lines(rows):
    """One frame as lines of rich segments, neighbouring cells of one colour merged (built once per frame)."""
    from rich.segment import Segment
    from rich.style import Style

    lines = []
    for cells in dog.to_cells(rows):
        line, run, key = [], "", None
        for ch, fg, bg in cells:
            if (fg, bg) != key and run:
                line.append(Segment(run, None if key[0] is None else Style(color=key[0], bgcolor=key[1])))
                run = ""
            run, key = run + ch, (fg, bg)
        if run:
            line.append(Segment(run, None if key[0] is None else Style(color=key[0], bgcolor=key[1])))
        lines.append(line)
    return lines


def _hms(seconds) -> str:
    if seconds is None:
        return "-:--:--"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


class _Lines:
    """A renderable of ready segment lines, each cut to the terminal width."""

    __slots__ = ("lines",)

    def __init__(self, lines):
        self.lines = lines

    def __rich_console__(self, console, options):
        from rich.segment import Segment

        new_line = Segment.line()
        for line in self.lines:
            yield from Segment.adjust_line_length(line, options.max_width, pad=False)
            yield new_line


class ProgressDisplay:
    """Header lines, the live bar and the end summary of one predict run.

    Use as a context manager around the prediction loop; feed it with :meth:`file_progress` (within a file) and
    :meth:`file_done`. Works in every mode: ``blank`` still counts, for :meth:`summary`.
    """

    def __init__(self, mode: str, total_bytes: int, n_files: int, stream=None, quiet: bool = False, console=None):
        if mode not in MODES:
            raise ValueError(f"progress mode {mode!r} (choose from {', '.join(MODES)})")
        self.mode = "blank" if quiet else mode
        self.quiet = quiet
        self.stream = sys.stderr if stream is None else stream
        self.total_bytes = max(1, int(total_bytes))
        self.n_files = n_files
        self.done_bytes = 0
        self.files_done = 0
        self.bp = 0
        self.genes = 0
        self.console = console
        self._live = None
        self._bars = {}
        self._shown = 0.0
        self._speed = None  # bytes / s over the last SPEED_WINDOW_SECONDS; None until two samples
        self._samples = deque()
        self._t_end = None
        self._last_advance = None  # monotonic time of the last forward move; None until the first
        self._finished = False
        self._t0 = time.monotonic()
        self._swapped = []
        if self.mode != "blank" and self.console is None:
            from rich.console import Console

            self.console = Console(file=self.stream, highlight=False)
        if self.mode == "fudge" and self.console.color_system not in ("truecolor", "256"):
            self.mode = "normal"  # 16 colours cannot draw her

    def print(self, text: str) -> None:
        if self.quiet:
            return
        if self.console is not None:
            self.console.print(text, highlight=False, markup=False)
        else:
            print(text, file=self.stream, flush=True)

    def summary(self, elapsed_seconds: float, predict_seconds: float, output_dir: str, files) -> None:
        rate = self.bp / 1e6 / predict_seconds if predict_seconds > 0 else 0.0
        self.print(f"Done in {elapsed_seconds:.1f} s · {self.genes:,} genes · {rate:.1f} Mbp/s")
        self.print(f"Output: {output_dir.rstrip(os.sep)}/  ({', '.join(files)})")

    def file_progress(self, file_bytes: int, fraction: float) -> None:
        """The pipeline's callback for the current file: ``fraction`` (0-1) of ``file_bytes`` done."""
        self._update(self.done_bytes + file_bytes * min(max(fraction, 0.0), 1.0))

    def file_done(self, file_bytes: int, bp: int = 0, genes: int = 0) -> None:
        self.done_bytes += int(file_bytes)
        self.files_done += 1
        self.bp += int(bp)
        self.genes += int(genes)
        self._update(self.done_bytes)

    def _update(self, completed: float) -> None:
        if completed <= self._shown:
            return
        now = time.monotonic()
        self._shown = completed
        self._last_advance = now
        if self._live is not None:  # the remaining-time estimate
            samples = self._samples
            samples.append((now, completed))
            while len(samples) > 2 and now - samples[0][0] > SPEED_WINDOW_SECONDS:
                samples.popleft()
            (t0, c0), (t1, c1) = samples[0], samples[-1]
            self._speed = (c1 - c0) / (t1 - t0) if t1 > t0 and c1 > c0 else self._speed

    def looking(self, now: float | None = None) -> bool:
        """True when Fudge faces you: before any progress, on a stall, and once the bar is full."""
        now = time.monotonic() if now is None else now
        return self._shown >= self.total_bytes or self._last_advance is None or now - self._last_advance > STALL_SECONDS

    def _bar(self, halves: int, finished: bool):
        """The bar's segments for ``halves`` filled half-cells (rich's ProgressBar, cached: 81 states at most)."""
        key = (halves, finished)
        segs = self._bars.get(key)
        if segs is None:
            from rich.segment import Segment
            from rich.style import Style

            done, back = Style(color=PURPLE), Style(color="grey23")
            count, half = divmod(halves, 2)
            segs = [Segment("\u2501" * count, done)] if count else []
            if half:
                segs.append(Segment("\u2578", done))
            remaining = BAR_WIDTH - count - half
            if remaining and not self.console.no_color and self.console.color_system is not None:
                if not half and count:
                    segs.append(Segment("\u257a", back))
                    remaining -= 1
                if remaining:
                    segs.append(Segment("\u2501" * remaining, back))
            self._bars[key] = segs
        return segs

    def _bar_line(self, now: float):
        from rich.segment import Segment
        from rich.style import Style

        finished = self._finished
        halves = (
            2 * BAR_WIDTH if finished else int(BAR_WIDTH * 2 * min(self._shown, self.total_bytes) / self.total_bytes)
        )
        percent = 100.0 * min(self._shown, self.total_bytes) / self.total_bytes
        if finished:
            remaining = 0
        elif self._speed:
            remaining = math.ceil((self.total_bytes - self._shown) / self._speed)
        else:
            remaining = None
        elapsed = (self._t_end or now) - self._t_start
        text = f" {percent:>3.0f}% · {self.bp / 1e6:.1f} Mbp · {self.files_done}/{self.n_files} files "
        return [
            Segment(LABEL + " "),
            *self._bar(halves, finished),
            Segment(text),
            Segment(_hms(elapsed), Style(color="yellow")),
            Segment(" < "),
            Segment(_hms(remaining), Style(color="cyan")),
        ]

    def __rich__(self):
        from rich.segment import Segment

        now = time.monotonic()
        bar = self._bar_line(now)
        if self.mode != "fudge" or self._t_end is not None:
            return _Lines([bar])
        tick = int((now - self._t0) / TICK_SECONDS)
        if self.looking(now):
            frame = self._look[((tick // 3) % 2 == 0, (tick % 26) in (16, 17))]
        else:
            frame = self._walk[((tick // 2) % dog.WALK_STEPS, (tick // 4) % 2 == 0)]
        filled = int(min(self._shown, self.total_bytes) / self.total_bytes * BAR_WIDTH)
        pad = max(0, len(LABEL) + 1 + filled - dog.W + 2)
        if pad:
            pad_segment = Segment(" " * pad)
            frame = [[pad_segment, *line] for line in frame]
        return _Lines([*frame, bar])

    def __enter__(self):
        if self.mode == "blank":
            return self
        from rich.live import Live

        if self.mode == "fudge":
            self._walk = {
                (step, wag): _sprite_lines(dog.compose(step, wag=wag))
                for step in range(dog.WALK_STEPS)
                for wag in (False, True)
            }
            self._look = {
                (wag, blink): _sprite_lines(dog.compose(look=True, wag=wag, blink=blink))
                for wag in (False, True)
                for blink in (False, True)
            }
        self._t_start = time.monotonic()
        self._live = Live(self, console=self.console, refresh_per_second=REFRESH_PER_SECOND, transient=False)
        self._live.start()
        self._route_logging()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._live is None:
            return False
        try:
            if exc_type is None:
                self._finished = True
                self._shown = float(self.total_bytes)
            self._t_end = time.monotonic()
            self._live.stop()  # the last frame, the bar alone, stays on screen
        finally:
            self._restore_logging()
            self._live = None
        return False

    def _route_logging(self) -> None:
        """Log records written while the bar is up go above it: point stderr / stdout log handlers at rich's
        redirected streams (Live replaced ``sys.stderr`` / ``sys.stdout``) until :meth:`__exit__`."""
        targets = {id(sys.__stderr__): sys.stderr, id(sys.__stdout__): sys.stdout, id(self.stream): sys.stderr}
        for handler in logging.getLogger().handlers:
            if type(handler) is logging.StreamHandler and id(handler.stream) in targets:
                self._swapped.append((handler, handler.stream))
                handler.setStream(targets[id(handler.stream)])

    def _restore_logging(self) -> None:
        for handler, stream in self._swapped:
            handler.setStream(stream)
        self._swapped = []
