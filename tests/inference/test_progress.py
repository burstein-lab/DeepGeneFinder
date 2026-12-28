"""predict's progress display (fudge / normal / blank) and its wiring into ``gene-finder predict``."""

import io
import logging
import os
import unittest
from unittest import mock

from gene_finder.inference import progress, run
from gene_finder.utils import dog_sprite as dog


class _Tty(io.StringIO):
    def isatty(self):
        return True


def _terminal(columns=120, lines=40):
    return mock.patch.object(progress.shutil, "get_terminal_size", return_value=os.terminal_size((columns, lines)))


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "TERM")}
    env.update(extra)
    return mock.patch.dict(os.environ, env, clear=True)


def _console(color_system="truecolor"):
    from rich.console import Console

    return Console(file=_Tty(), force_terminal=True, color_system=color_system, width=140, highlight=False)


class ResolveModeTest(unittest.TestCase):
    def test_terminal_gets_what_was_asked(self):
        with _env(TERM="xterm-256color"), _terminal():
            for mode in progress.MODES:
                self.assertEqual(progress.resolve_mode(mode, _Tty()), mode)

    def test_not_a_terminal_is_blank(self):
        with _env():
            for mode in progress.MODES:
                self.assertEqual(progress.resolve_mode(mode, io.StringIO()), "blank")

    def test_quiet_and_dumb_terminal_are_blank(self):
        with _env(TERM="xterm"), _terminal():
            self.assertEqual(progress.resolve_mode("fudge", _Tty(), quiet=True), "blank")
        with _env(TERM="dumb"), _terminal():
            self.assertEqual(progress.resolve_mode("fudge", _Tty()), "blank")

    def test_fudge_falls_back_to_the_plain_bar(self):
        with _env(TERM="xterm", NO_COLOR="1"), _terminal():
            self.assertEqual(progress.resolve_mode("fudge", _Tty()), "normal")
        with _env(TERM="xterm"), _terminal(columns=progress.MIN_COLUMNS - 1):
            self.assertEqual(progress.resolve_mode("fudge", _Tty()), "normal")
        with _env(TERM="xterm"), _terminal(lines=progress.MIN_LINES - 1):
            self.assertEqual(progress.resolve_mode("fudge", _Tty()), "normal")

    def test_closed_stream_is_blank(self):
        s = io.StringIO()
        s.close()
        self.assertEqual(progress.resolve_mode("fudge", s), "blank")


class BlankDisplayTest(unittest.TestCase):
    def test_counts_and_summary(self):
        out = io.StringIO()
        d = progress.ProgressDisplay("blank", total_bytes=300, n_files=2, stream=out)
        with d:
            d.file_done(100, bp=200_000_000, genes=200_000)
            d.file_progress(200, 0.5)
            d.file_done(200, bp=212_600_000, genes=201_233)
        self.assertEqual((d.files_done, d.bp, d.genes, d.done_bytes), (2, 412_600_000, 401_233, 300))
        d.summary(7.24, 7.2, "out/", ["predictions.gff3", "report.html"])
        self.assertEqual(
            out.getvalue().splitlines(),
            ["Done in 7.2 s · 401,233 genes · 57.3 Mbp/s", "Output: out/  (predictions.gff3, report.html)"],
        )

    def test_quiet_prints_nothing(self):
        out = io.StringIO()
        d = progress.ProgressDisplay("fudge", total_bytes=10, n_files=1, stream=out, quiet=True)
        self.assertEqual(d.mode, "blank")
        d.print("Backend: x")
        d.summary(1.0, 1.0, "out", ["report.html"])
        self.assertEqual(out.getvalue(), "")

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            progress.ProgressDisplay("dog", 1, 1)


class LiveDisplayTest(unittest.TestCase):
    def test_fudge_looks_walks_waits_and_finishes(self):
        console = _console()
        d = progress.ProgressDisplay("fudge", total_bytes=1000, n_files=2, console=console)
        self.assertEqual(d.mode, "fudge")
        with d:
            self.assertTrue(d.looking())  # hello: no progress yet (the model is loading)
            d.file_progress(500, 0.4)
            self.assertFalse(d.looking())  # the bar moves: she trots
            self.assertTrue(d.looking(now=d._last_advance + progress.STALL_SECONDS + 0.1))  # a stall
            d.file_done(500, bp=5_000_000, genes=5_000)
            d.file_progress(500, 0.2)
            d.file_progress(500, 0.1)  # the bar never moves back
            self.assertEqual(d._shown, 600)
            console.print(d.__rich__())
            d.file_done(500, bp=5_000_000, genes=5_000)
            self.assertTrue(d.looking())  # the bar is full: she faces you while the outputs are written
        self.assertEqual(len(d.__rich__().lines), 1)  # done: the bar alone, Fudge has left
        text = console.file.getvalue()
        self.assertIn("Predicting", text)
        self.assertIn("100%", text)
        self.assertIn("2/2 files", text)
        self.assertIn("10.0 Mbp", text)
        self.assertTrue({"\u2580", "\u2584", "\u2588"} & set(text))

    def test_fudge_rides_the_bar_head(self):
        d = progress.ProgressDisplay("fudge", total_bytes=100, n_files=1, console=_console())

        def top_line():  # the sprite's first line as plain text
            return "".join(segment.text for segment in d.__rich__().lines[0])

        with d:
            first = top_line()
            d.file_done(100)
            last = top_line()
        self.assertEqual(len(first), dog.W)  # at 0 % she stands at the left edge (no padding)
        # at 100 % her nose is at the bar's head: padding = label + space + bar - sprite + 2
        self.assertEqual(len(last) - dog.W, len(progress.LABEL) + 1 + progress.BAR_WIDTH - dog.W + 2)

    def test_normal_has_no_dog_and_16_colours_get_the_plain_bar(self):
        console = _console()
        d = progress.ProgressDisplay("normal", total_bytes=10, n_files=1, console=console)
        with d:
            d.file_done(10)
        text = console.file.getvalue()
        self.assertIn("100%", text)
        self.assertFalse({"\u2580", "\u2584", "\u2588"} & set(text))  # the bar alone: no dog pixels
        d16 = progress.ProgressDisplay("fudge", total_bytes=10, n_files=1, console=_console("standard"))
        self.assertEqual(d16.mode, "normal")

    def test_bar_draws_as_rich_progress_bar(self):
        from rich.progress_bar import ProgressBar
        from rich.segment import Segment

        def drawn(segments):
            return [(s.text, str(s.style)) for s in Segment.simplify(segments) if s.text not in ("", "\n")]

        console = _console()
        d = progress.ProgressDisplay("normal", total_bytes=1000, n_files=1, console=console)
        options = console.options.update(width=progress.BAR_WIDTH)
        for done in range(0, 1001, 7):
            with self.subTest(done=done):
                bar = ProgressBar(1000, done, progress.BAR_WIDTH, complete_style=progress.PURPLE)
                bar.finished_style = progress.PURPLE
                halves = int(progress.BAR_WIDTH * 2 * done / 1000)
                self.assertEqual(drawn(d._bar(halves, False)), drawn(console.render(bar, options)))

    def test_elapsed_and_remaining(self):
        self.assertEqual(progress._hms(None), "-:--:--")
        self.assertEqual(progress._hms(3725.9), "1:02:05")
        d = progress.ProgressDisplay("normal", total_bytes=100, n_files=1, console=_console())
        clock = mock.patch.object(progress.time, "monotonic")
        with clock as now:
            now.return_value = 1000.0
            d.__enter__()
            d._live.stop()
            d.file_progress(100, 0.2)  # 20 bytes at t = 1000
            self.assertIsNone(d._speed)  # one sample: no estimate yet
            now.return_value = 1004.0
            d.file_progress(100, 0.6)  # 40 more in 4 s: 10 bytes/s, 40 to go
            line = "".join(s.text for s in d._bar_line(1004.0))
            self.assertIn(" 60% · 0.0 Mbp · 0/1 files 0:00:04 < 0:00:04", line)
            now.return_value = 1006.0
            d.__exit__(None, None, None)
        line = "".join(s.text for s in d._bar_line(2000.0))
        self.assertIn("100% · 0.0 Mbp · 0/1 files 0:00:06 < 0:00:00", line)  # the clock stops at the end

    def test_log_records_go_above_the_bar_and_handlers_are_restored(self):
        console = _console()
        handler = logging.StreamHandler(console.file)
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            d = progress.ProgressDisplay("normal", total_bytes=10, n_files=1, console=console, stream=console.file)
            with d:
                self.assertIsNot(handler.stream, console.file)
            self.assertIs(handler.stream, console.file)
            with self.assertRaises(RuntimeError), d:  # an error mid-run restores them too
                raise RuntimeError
            self.assertIs(handler.stream, console.file)
        finally:
            root.removeHandler(handler)


class PredictCliTest(unittest.TestCase):
    def test_flags(self):
        p = run.build_parser()
        self.assertEqual(p.parse_args(["x.fa"]).progress, "fudge")
        self.assertEqual(p.parse_args(["x.fa", "--progress", "blank"]).progress, "blank")
        self.assertTrue(p.parse_args(["x.fa", "-q"]).quiet)
        self.assertTrue(p.parse_args(["x.fa", "-v"]).verbose)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            p.parse_args(["x.fa", "-q", "-v"])
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            p.parse_args(["x.fa", "--progress", "dog"])

    def test_output_files(self):
        self.assertEqual(
            run.output_files(["gff3", "faa", "tsv"], True, False, True),
            ["predictions.gff3", "predictions.tsv", "predictions.faa", "report.html"],
        )
        self.assertEqual(run.output_files(["parquet"], False, True, False), ["predictions.parquet", "predictions.ffn"])

    def test_human_bytes(self):
        self.assertEqual(run._human_bytes(999), "999 B")
        self.assertEqual(run._human_bytes(418_200_000), "418.2 MB")
        self.assertEqual(run._human_bytes(2_500_000_000_000), "2500.0 GB")

    def test_predict_files_feeds_the_display(self):
        class Out(list):
            def to_dataframe(self):
                import pandas as pd

                return pd.DataFrame({"start": list(self)})

        pipeline = mock.Mock(contig_genetic_codes=None, resolved_genetic_code=11)
        pipeline.last_input_bp = 1_000

        def predict(path, progress_callback=None):
            if progress_callback is not None:
                progress_callback(0.5, "Running inference")
            return Out([1, 2, 3])

        pipeline.predict.side_effect = predict
        for mode, passes_callback in (("blank", False), ("normal", True)):
            with self.subTest(mode=mode):
                display = mock.Mock(mode=mode)
                pipeline.predict.reset_mock()
                run.predict_files(pipeline, ["a.fa", "b.fa"], False, False, display=display, sizes=[10, 20])
                self.assertEqual(display.file_done.call_args_list, [mock.call(10, 1_000, 3), mock.call(20, 1_000, 3)])
                self.assertEqual("progress_callback" in pipeline.predict.call_args.kwargs, passes_callback)
                if passes_callback:
                    display.file_progress.assert_called_with(20, 0.5)

    def test_a_mocked_pipeline_without_a_base_count(self):
        pipeline = mock.Mock(
            contig_genetic_codes=None, resolved_genetic_code=11
        )  # last_input_bp is a Mock, not an int: counted as 0
        pipeline.predict.return_value = mock.MagicMock(__len__=lambda s: 0)
        display = mock.Mock(mode="blank")
        run.predict_files(pipeline, ["a.fa"], False, False, display=display, sizes=[5])
        display.file_done.assert_called_once_with(5, 0, 0)


if __name__ == "__main__":
    unittest.main()
