"""The conventions the commands share, so that what is learned on one carries to the next.

Each test here states a rule and checks every command against it. A new command that breaks one fails with the
rule in the message, which is the point: the CLI grew to fifteen commands with seven spellings for "where the
output goes", and nothing noticed.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gene_finder.__main__ import COMMANDS
from gene_finder.__main__ import main as gf_main
from gene_finder.cli_common import _Removed, output_dir, output_file, show_expert
from gene_finder.inference.inference_config import InferenceConfig

# Where a command puts what it writes. -o is the short flag everywhere; the long one says what it takes.
WRITES_A_DIRECTORY = {"predict", "deploy", "tune-partial"}
WRITES_A_FILE = {"benchmark-altcode", "regression", "train-two-phase", "taxonomy", "export-tensorrt"}
# No -o: these print their result (check-gpu, identify-table, and benchmark-genome, whose --save-thresholds
# writes a named artefact rather than the benchmark's output), write beside their input (tune-reranker: sidecars
# next to each checkpoint), or write more than one thing (the halo caches: --out-det and --out-group are two
# files, and one -o could not name both).
NO_OUTPUT_OPTION = {
    "check-gpu",
    "identify-table",
    "benchmark-genome",
    "tune-reranker",
    "build-halo-cache",
    "merge-halo-cache",
}

# predict's expert options (--help-all): the setting each one is, as the -c config spells it.
EXPERT = [
    (["--wis"], {"wis_enabled": True}),
    (["--no-wis"], {"wis_enabled": False}),
    (["--overlap-budget", "30"], {"wis_overlap_budget": 30}),
    (["--wis-weight", "score"], {"wis_weight_fn": "score"}),
    (["--wis-per-strand"], {"wis_cross_strand": False}),
    (["--keep-argmax-with-wis"], {"keep_argmax_with_wis": True}),
    (["--no-keep-argmax-with-wis"], {"keep_argmax_with_wis": False}),
    (["--length-threshold"], {"length_threshold_enabled": True}),
    (["--no-length-threshold"], {"length_threshold_enabled": False}),
    (["--length-bins", "[[300, 0.6], [null, 0.4]]"], {"length_threshold_bins": [(300, 0.6), (None, 0.4)]}),
    (["--top-k-per-stop-frame", "3"], {"top_k_per_stop_frame": 3}),
    (["--no-tensor-cores"], {"use_tensor_cores": False}),
]


# What a value is called, wherever it appears. A new name belongs here only when none of these fits.
VALUE_NAMES = {
    "N",  # a count
    "F",  # a fraction or other float
    "K",  # a small count that names an algorithm's k
    "BP",  # a length in bases
    "CODONS",  # a length in codons
    "PATH",  # a file
    "DIR",  # a directory
    "NAME",  # a model, a contig, a genome
    "ID",  # a gene id from the output
    "POS",  # contig:start-stop[:strand]
    "FMT",  # an output format, or a list of them
    "JSON",  # inline JSON
    "LIST",  # comma-separated values
    "EXT",  # a file extension
    "DEV",  # a torch device
    "TEXT",  # free text recorded in an output file
}


def parser_of(command: str, everything: bool = True) -> argparse.ArgumentParser:
    """The parser a command builds, without running it; with the expert options shown, so the rules cover them too."""
    parser = importlib.import_module(COMMANDS[command]["module"]).build_parser()
    if everything:
        show_expert(parser)
    return parser


def removed_spellings() -> dict:
    """Every spelling this release replaced and the option its error names, as the parsers hold them: a table here
    would have to be updated by hand whenever the CLI changes."""
    return {(name, f): a.instead for name in COMMANDS for a in parser_of(name)._actions
            if isinstance(a, _Removed) for f in a.option_strings}  # fmt: skip


def options_of(parser) -> set:
    return {flag for action in parser._actions for flag in action.option_strings}


class CommandListingTests(unittest.TestCase):
    def test_every_command_says_what_it_does_in_one_short_line(self):
        """The listing is the first thing a new user reads: it has to fit a terminal."""
        for name, info in COMMANDS.items():
            with self.subTest(name):
                self.assertTrue(info.get("help"), f"{name}: no one-line help")
                self.assertLessEqual(len(info["help"]), 55, f"{name}: one-line help is too long for the listing")
                self.assertIn("group", info, f"{name}: no group")

    def test_the_listing_fits_eighty_columns(self):
        """Everything `gene-finder` prints with no arguments, the banner and the credit included."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit), patch("sys.argv", ["gene-finder"]):
            gf_main()
        for line in out.getvalue().splitlines():
            self.assertLessEqual(len(line), 80, f"wider than a terminal: {line!r}")

    def test_every_command_help_fits_eighty_columns(self):
        """--help is read in a terminal; argparse wraps what it is given, not a hand-wrapped description."""
        for name in COMMANDS:
            with self.subTest(name), patch.dict(os.environ, {"COLUMNS": "80"}):
                for line in parser_of(name).format_help().splitlines():
                    self.assertLessEqual(len(line), 80, f"{name}: wider than a terminal: {line!r}")


class EveryCommandTests(unittest.TestCase):
    def test_every_command_builds_its_parser_where_it_can_be_read(self):
        """``build_parser()`` without side effects: the tests below, and --help, depend on it."""
        for name in COMMANDS:
            with self.subTest(name):
                self.assertIsInstance(parser_of(name), argparse.ArgumentParser)

    def test_building_a_parser_changes_nothing(self):
        """--help must cost nothing: no directory made, no variable set, nothing printed before the command runs."""
        for name in COMMANDS:
            importlib.import_module(COMMANDS[name]["module"])  # imports may touch the environment; the build may not
            env, cwd, out = dict(os.environ), os.getcwd(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                parser_of(name)
            with self.subTest(name):
                self.assertEqual(dict(os.environ), env, f"{name}: build_parser() changed the environment")
                self.assertEqual(os.getcwd(), cwd, f"{name}: build_parser() changed the working directory")
                self.assertEqual(out.getvalue(), "", f"{name}: build_parser() printed")

    def test_every_positional_has_help(self):
        """The input a command takes is the first thing --help has to explain."""
        for name in COMMANDS:
            for action in parser_of(name)._actions:
                if action.option_strings or action.help is argparse.SUPPRESS:
                    continue
                with self.subTest(f"{name} {action.dest}"):
                    self.assertTrue(action.help, f"{name}: the {action.dest} argument has no help")

    def test_a_long_list_of_options_is_divided(self):
        """Past twenty options a flat list is unreadable, which is what this whole file is about."""
        for name in COMMANDS:
            parser = parser_of(name)
            visible = [a for a in parser._actions if a.option_strings and a.help is not argparse.SUPPRESS]
            if len(visible) <= 20:
                continue
            groups = [g for g in parser._action_groups if g.title not in ("positional arguments", "options")]
            with self.subTest(name):
                self.assertGreater(len(groups), 1, f"{name}: {len(visible)} options in one list; give them groups")

    def test_every_command_describes_itself(self):
        for name in COMMANDS:
            with self.subTest(name):
                self.assertTrue((parser_of(name).description or "").strip(), f"{name}: --help says nothing")

    def test_every_option_has_help(self):
        """An option no one can read about is an option no one will use."""
        for name in COMMANDS:
            for action in parser_of(name)._actions:
                if not action.option_strings or action.help is argparse.SUPPRESS:
                    continue
                with self.subTest(f"{name} {action.option_strings[0]}"):
                    self.assertTrue(action.help, f"{name} {action.option_strings[0]}: no help")

    def test_a_model_is_named_the_same_way_everywhere(self):
        """``--model NAME`` is a shipped model and ``--ckpt PATH`` any checkpoint; never both at once."""
        for name in COMMANDS:
            flags = options_of(parser_of(name))
            if "--model" not in flags:
                continue
            with self.subTest(name):
                self.assertIn("--ckpt", flags, f"{name}: --model without --ckpt")
                groups = [
                    {f for a in g._group_actions for f in a.option_strings}
                    for g in parser_of(name)._mutually_exclusive_groups
                ]
                self.assertTrue(
                    any({"--model", "--ckpt"} <= g for g in groups), f"{name}: --model and --ckpt are not exclusive"
                )

    def test_a_checkpoint_is_shown_as_a_path_everywhere(self):
        """One metavar, not five: CKPT in one command and CHECKPOINT in the next reads like two options."""
        for name in COMMANDS:
            for action in parser_of(name)._actions:
                if "--ckpt" in action.option_strings:
                    with self.subTest(name):
                        self.assertEqual(action.metavar, "PATH", f"{name}: --ckpt shows {action.metavar}")

    def test_every_option_says_what_it_does_when_left_out(self):
        """A default a reader has to guess is the commonest reason to leave --help for the wiki."""
        for name in COMMANDS:
            for action in parser_of(name)._actions:
                if not action.option_strings or action.help in (None, argparse.SUPPRESS):
                    continue
                if isinstance(action, (argparse._HelpAction, argparse._VersionAction, argparse.BooleanOptionalAction)):
                    continue
                if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
                    continue
                if action.default is None or action.default is False or action.default is argparse.SUPPRESS:
                    continue  # by identity: a default of 0 is one to state
                with self.subTest(f"{name} {action.option_strings[0]}"):
                    self.assertIn("default", action.help.lower(), f"{name} {action.option_strings[0]}")

    def test_no_help_text_holds_a_path_from_the_machine_that_wrote_it(self):
        """%(default)s on a path computed at import time prints the developer's home directory to every user."""
        for name in COMMANDS:
            help_text = parser_of(name).format_help()
            for line in help_text.splitlines():
                with self.subTest(name):
                    self.assertNotRegex(line, r"(?<![\w/])/(home|Users|media|mnt)/", f"{name}: {line!r}")

    def test_a_value_is_named_from_one_small_vocabulary(self):
        """--tune-dir DIR says what to put there; --tune-dir TUNE_DIR shouts the option back and says nothing."""
        for name in COMMANDS:
            for action in parser_of(name)._actions:
                if not action.option_strings or action.help in (None, argparse.SUPPRESS) or action.nargs == 0:
                    continue
                if action.choices or isinstance(action, (argparse._HelpAction, argparse._VersionAction)):
                    continue
                shown = action.metavar or action.dest.upper()
                with self.subTest(f"{name} {action.option_strings[0]}"):
                    self.assertIn(
                        shown, VALUE_NAMES, f"{name} {action.option_strings[0]}: {shown} is not one of the names"
                    )


class BackendReasonTests(unittest.TestCase):
    """When the C++ engine cannot honour a setting, the run says which option set it: that name must be real."""

    def test_the_reason_names_an_option_predict_still_takes(self):
        from gene_finder.inference.cpp_backend import _OPTION

        live = options_of(parser_of("predict"))
        for key, option in _OPTION.items():
            with self.subTest(key):
                self.assertIn(option.split()[0], live, f"{key}: the reason names {option}, which predict dropped")

    def test_a_reason_that_is_not_an_option_is_a_sentence(self):
        """One value of an option is meant, so the reason is written out rather than printed as a flag."""
        from gene_finder.inference.cpp_backend import _OPTION, _REASON

        self.assertFalse(set(_REASON) & set(_OPTION), "a key cannot have both a reason and an option")
        for key, said in _REASON.items():
            with self.subTest(key):
                self.assertNotRegex(said, r"^--", f"{key}: {said!r} reads as a flag")


class OutputOptionTests(unittest.TestCase):
    def test_a_command_with_nothing_to_place_has_no_dash_o(self):
        """-o means where the output goes. A command that writes nothing may not spell something else with it."""
        for name in sorted(NO_OUTPUT_OPTION):
            with self.subTest(name):
                self.assertNotIn("-o", options_of(parser_of(name)), f"{name}: -o is where the output goes")

    def test_the_long_name_says_which_it_is(self):
        """--output-dir takes a directory and --output does not: the help has to agree with the name."""
        for name in COMMANDS:
            for action in parser_of(name)._actions:
                if "-o" not in action.option_strings:
                    continue
                directory = "--output-dir" in action.option_strings
                with self.subTest(name):
                    self.assertEqual(
                        action.metavar, "DIR" if directory else "PATH", f"{name}: -o shows {action.metavar}"
                    )
                    said = (action.help or "").lower()
                    self.assertEqual(
                        directory, "director" in said, f"{name}: {action.option_strings} does not match its help"
                    )

    def test_every_command_is_placed(self):
        """Adding a command means saying what it writes - the sets here must cover them all."""
        placed = WRITES_A_DIRECTORY | WRITES_A_FILE | NO_OUTPUT_OPTION
        self.assertEqual(placed, set(COMMANDS), f"not placed: {set(COMMANDS) ^ placed}")

    def test_a_directory_is_output_dir(self):
        for name in sorted(WRITES_A_DIRECTORY):
            with self.subTest(name):
                flags = options_of(parser_of(name))
                self.assertIn("-o", flags, f"{name}: no -o")
                self.assertIn("--output-dir", flags, f"{name}: writes a directory, so -o is --output-dir")

    def test_a_file_is_output(self):
        for name in sorted(WRITES_A_FILE):
            with self.subTest(name):
                flags = options_of(parser_of(name))
                self.assertIn("-o", flags, f"{name}: no -o")
                self.assertIn("--output", flags, f"{name}: writes one file, so -o is --output")

    def test_no_other_spelling_of_the_output_option(self):
        """The seven spellings of 0.2.x are gone; each is known only to name its replacement."""
        stale = {"--out", "--out-root", "--out-dir", "--output-path"}
        for name in COMMANDS:
            for action in parser_of(name)._actions:
                if action.help is argparse.SUPPRESS:  # a removed spelling, known only to name its replacement
                    continue
                with self.subTest(f"{name} {action.option_strings}"):
                    self.assertFalse(stale & set(action.option_strings), f"{name}: {action.option_strings}")


class RemovedSpellingTests(unittest.TestCase):
    """A replaced spelling fails naming the option to use, not with 'unrecognized arguments'."""

    def test_each_fails_naming_an_option_that_exists(self):
        """With a value or without: ``--gbm-model x`` and ``--no-gbm`` are both in someone's script."""
        for (name, flag), instead in removed_spellings().items():
            live = {f for a in parser_of(name)._actions if not isinstance(a, _Removed) for f in a.option_strings}
            for argv in ([flag], [flag, "7"]):
                err = io.StringIO()
                with self.subTest(f"{name} {argv}"):
                    with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                        parser_of(name).parse_args(argv)
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn(instead, err.getvalue(), f"{flag}: the error does not name what replaced it")
                    self.assertIn(re.search(r"--[a-z-]+", instead).group(), live)

    def test_a_removed_spelling_is_not_in_help(self):
        for name, flag in removed_spellings():
            with self.subTest(f"{name} {flag}"):
                self.assertNotRegex(parser_of(name).format_help(), rf"(?<!\S){flag}(?![\w-])")


class DocumentedCommandTests(unittest.TestCase):
    """A command a reader copies out of the README or the wiki runs, in the spelling --help shows."""

    def test_every_documented_option_is_current(self):
        root = Path(__file__).resolve().parent.parent
        seen = 0
        for page in [root / "README.md", *sorted((root / "wiki").glob("*.md"))]:
            text = page.read_text(encoding="utf-8").replace("\\\n", " ")
            for command, rest in re.findall(r"(?<![\w-])gene-finder ([a-z-]+)([^\n`|#;)]*)", text):
                if command not in COMMANDS:
                    continue
                current = {
                    f for a in parser_of(command)._actions if not isinstance(a, _Removed) for f in a.option_strings
                }
                for flag in re.findall(r"(?<!\S)--[a-z][a-z-]*", rest):
                    seen += 1
                    with self.subTest(f"{page.name}: gene-finder {command} {flag}"):
                        self.assertIn(flag, current)
        self.assertGreater(seen, 50, "the pattern no longer finds the documented commands")


class ExpertOptionTests(unittest.TestCase):
    """predict's ablation options: out of --help's way, in --help-all, and the same settings as their config keys."""

    def test_help_points_at_them_and_help_all_lists_them(self):
        short, full = parser_of("predict", everything=False).format_help(), parser_of("predict").format_help()
        self.assertIn("--help-all", short)
        for argv, _settings in EXPERT:
            with self.subTest(argv[0]):
                self.assertNotRegex(short, rf"(?<!\S){argv[0]}(?![\w-])")
                self.assertRegex(full, rf"(?<!\S){argv[0]}(?![\w-])")

    def test_help_all_prints_and_exits(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
            parser_of("predict", everything=False).parse_args(["--help-all"])
        self.assertEqual(cm.exception.code, 0)
        self.assertGreater(len(out.getvalue()), len(parser_of("predict", everything=False).format_help()))

    def test_each_is_the_setting_the_config_names(self):
        from gene_finder.inference.run import resolve_cfg_kwargs

        fields = {f.name for f in dataclasses.fields(InferenceConfig)}
        for argv, settings in EXPERT:
            with self.subTest(argv[0]):
                p = parser_of("predict")
                got = resolve_cfg_kwargs(p, p.parse_args(["g.fa", *argv]))
                self.assertLessEqual(set(settings), fields)
                self.assertEqual({k: got.get(k) for k in settings}, settings)


class OutputPathTests(unittest.TestCase):
    """-o is checked before the work, so a long run cannot end with nowhere to write."""

    def test_a_missing_directory_is_made(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(os.path.isdir(output_dir(os.path.join(d, "a", "b"))))
            path = output_file(os.path.join(d, "c", "x.json"))
            self.assertTrue(os.path.isdir(os.path.dirname(path)))
            self.assertFalse(os.path.exists(path), "checking must not create the file")

    def test_the_wrong_kind_of_path_is_one_line(self):
        """One line (a SystemExit, no traceback) that names the option the reader typed."""
        for call in (lambda: output_dir(__file__), lambda: output_file(os.path.dirname(__file__))):
            with self.assertRaisesRegex(SystemExit, "-o"):
                call()
        with self.assertRaisesRegex(SystemExit, "--save-thresholds"):  # a command whose output is not -o
            output_file(os.path.dirname(__file__), "--save-thresholds")

    def test_a_benchmark_checks_it_first(self):
        from gene_finder.evaluation import altcode_eval

        with self.assertRaises(SystemExit):  # before the run, not after it
            altcode_eval.main(["--dir", "/nope", "--table", "4", "-o", os.path.dirname(__file__)])


class BadValueTests(unittest.TestCase):
    """A number that means nothing is refused, not run with."""

    def test_predict(self):
        for key, value in (
            *(("batch_size", 0), ("wis_overlap_budget", -1), ("top_k_per_stop_frame", -2)),
            *(("auto_gbm_min_len", -1), ("wis_weight_fn", "foo")),
        ):
            with self.subTest(key), self.assertRaisesRegex(ValueError, key):
                InferenceConfig(device="cpu", **{key: value})

    def test_an_option_another_one_makes_void(self):
        from gene_finder.inference.run import resolve_cfg_kwargs

        bins = ("--length-bins", "[[300, 0.6], [null, 0.4]]")
        for void in (
            ("--reranker", "off", "--reranker-model", "x.bin"),
            ("--reranker", "off", "--reranker-min-len", "5000"),
            ("--reranker", "all", "--reranker-min-len", "5000"),
            (*bins, "--threshold", "0.5"),
            (*bins, "--no-length-threshold"),
        ):
            p, err = parser_of("predict"), io.StringIO()
            args = p.parse_args(["g.fa", *void])
            with self.subTest(void), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                resolve_cfg_kwargs(p, args)
            self.assertEqual(cm.exception.code, 2)
        for fine in (("--reranker", "auto", "--reranker-min-len", "5000"), bins):
            p = parser_of("predict")
            resolve_cfg_kwargs(p, p.parse_args(["g.fa", *fine]))


class InputMistakeTests(unittest.TestCase):
    """What is wrong with the input is one line naming it: no traceback, and no run that looks like a success."""

    def fails(self, command, *argv):
        from gene_finder.__main__ import main

        err = io.StringIO()
        with patch("sys.argv", ["gene-finder", command, *argv]), contextlib.redirect_stderr(err):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
                main()
        self.assertNotIn(cm.exception.code, (0, None))
        return err.getvalue() + str(cm.exception.code)

    def test_a_config_value_of_the_wrong_type_names_the_setting(self):
        from gene_finder.inference.inference_config import InferenceConfig

        for key, value in (("wis_enabled", "false"), ("batch_size", "x"), ("batch_size", True), ("threshold", "0.5")):
            with self.subTest(key, value=value), self.assertRaisesRegex(ValueError, key):  # it names the setting
                InferenceConfig(**{"device": "cpu", "length_threshold_enabled": False, key: value})

    def test_a_file_that_is_no_checkpoint(self):
        import torch

        with tempfile.TemporaryDirectory() as d:
            text, empty, other = (os.path.join(d, n) for n in ("t.pt", "e.pt", "o.pt"))
            open(text, "w").write(">a\nACGT\n")
            open(empty, "w").close()
            torch.save({"weights": 1}, other)
            for path in (text, empty, other):
                argv = (__file__, "--ckpt", path, "--device", "cpu", "--backend", "python", "-o", os.path.join(d, "x"))
                with self.subTest(path):
                    self.assertNotIn("weights_only", self.fails("predict", *argv))  # torch's own text, not ours

    def test_regression_with_nothing_to_run_is_not_a_pass(self):
        for extra in ((), ("--list",)):
            self.fails("regression", "--only", "nosuch", *extra)  # it exits non-zero, rather than 0 with no check

    def test_training_names_the_missing_cache(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ("--full-cache", os.path.join(d, "no.npz"), "-o", os.path.join(d, "m.pt"))
            message = self.fails("train-two-phase", *argv)
            self.assertIn("--full-cache", message)  # which option, and which path, not how it is worded
            self.assertIn("no.npz", message)

    def test_deploy_without_a_cuda_pytorch(self):
        """It exports the engines from the model and checks them on the GPU: both need a CUDA build."""
        from gene_finder.inference import deploy

        with (
            patch.object(deploy, "_sh", return_value=SimpleNamespace(stdout="NVIDIA X, 8.9, 12282\n")),
            patch.dict(sys.modules, {"tensorrt": SimpleNamespace(__version__="10.8.0.43")}),
            patch("torch.cuda.is_available", return_value=False),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
        ):
            message = self.fails("deploy", "--dgf-infer", __file__)
        self.assertIn("CUDA", message)

    def test_deploy_without_tensorrt(self):
        from gene_finder.inference import deploy

        with (
            patch.object(deploy, "gpu_info", side_effect=ImportError("No module named 'tensorrt'")),
            patch.dict(os.environ),
        ):
            message = self.fails("deploy", "--dgf-infer", __file__, "--device", "0")
        self.assertIn("tensorrt", message)

    def test_the_checkpoint_of_a_command_that_loads_it_late(self):
        """deploy builds before it loads the model, and tune-reranker scores genome by genome."""
        with tempfile.TemporaryDirectory() as d:
            for command, argv in (
                ("deploy", ("--ckpt", os.path.join(d, "no.pt"))),
                ("tune-reranker", ("--ckpt", os.path.join(d, "no.pt"))),
                ("deploy", ("--ckpt", d)),
            ):
                with self.subTest(command, argv=argv):
                    self.assertIn(
                        os.path.join(d, "no.pt") if argv[1].endswith(".pt") else d, self.fails(command, *argv)
                    )
            self.fails("tune-reranker", "--ckpt", os.path.join(d, "*.pt"))  # a glob that matches nothing

    def test_an_output_path_of_a_later_step(self):
        """A file a command writes when its run is over is checked before it starts."""
        with tempfile.TemporaryDirectory() as d:
            missing = os.path.join(d, "nodir", "thr.json")
            argv = ("--model", "lean_cl1_edge", "--save-thresholds", missing, "--device", "cpu")
            genomes = [os.path.join(d, f"g{i}.fasta") for i in range(40)]
            with (
                patch("gene_finder.evaluation.genome_eval.genome_files", return_value=genomes),
                patch("gene_finder.evaluation.genome_eval.load_model", side_effect=InterruptedError),
            ):
                with self.assertRaises(InterruptedError):  # it got past the check, to the model
                    importlib.import_module("gene_finder.evaluation.genome_eval").main([*argv])
            self.assertTrue(os.path.isdir(os.path.dirname(missing)))

    def test_a_bare_gpu_number_is_a_device(self):
        required = {"benchmark-altcode": ("--dir", "d", "--table", "4", "-o", "o"), "predict": ("g.fa",)}
        required["tune-reranker"] = ("--ckpt", "m.pt")
        required["tune-partial"] = ("--ckpt", "m.pt", "--train-dir", "d")
        for command in ("predict", "benchmark-genome", "benchmark-altcode", "train-two-phase", *required):
            for value, want in (("1", "cuda:1"), ("cuda:0", "cuda:0"), ("cpu", "cpu")):
                with self.subTest(command, value=value):
                    args = parser_of(command).parse_args([*required.get(command, ()), "--device", value])
                    self.assertEqual(args.device, want)

    def test_protein_is_told_from_dna(self):
        from gene_finder.preprocess.fasta import looks_like_protein

        with tempfile.TemporaryDirectory() as d:
            for text, want in (
                (">p\nMKVLAAGIVGLLLAQWERTY\n", True),
                (">c\nACGTNNRYSWKMBDHV\n", False),
                ("not fasta\n", False),
                ("", False),
            ):
                path = os.path.join(d, "x.fa")
                open(path, "w").write(text)
                with self.subTest(text):
                    self.assertEqual(looks_like_protein(path), want)


class HelpCommandTests(unittest.TestCase):
    def test_help_is_a_command_too(self):
        from gene_finder.__main__ import main

        for argv, text in ((["help"], "quick start"), (["help", "check-gpu"], "usage: gene-finder check-gpu")):
            out = io.StringIO()
            with self.subTest(argv), contextlib.redirect_stdout(out), patch("sys.argv", ["gene-finder", *argv]):
                with self.assertRaises(SystemExit) as cm:
                    main()
            self.assertEqual(cm.exception.code, 0)
            self.assertIn(text, out.getvalue())


class InterruptTests(unittest.TestCase):
    def test_ctrl_c_is_one_line(self):
        err = io.StringIO()
        with patch("gene_finder.utils.gpu_check.main", side_effect=KeyboardInterrupt), contextlib.redirect_stderr(err):
            with patch("sys.argv", ["gene-finder", "check-gpu"]), self.assertRaises(SystemExit) as cm:
                gf_main()
        self.assertEqual((cm.exception.code, err.getvalue()), (130, "\nInterrupted.\n"))


class UsageTests(unittest.TestCase):
    """What a mistake prints: the line saying what is wrong, not a screenful of options above it."""

    def fail(self, command, argv):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            parser_of(command).parse_args(argv)
        self.assertEqual(cm.exception.code, 2)
        return err.getvalue()

    def test_the_usage_line_is_short_and_names_what_is_required(self):
        for name in COMMANDS:
            parser = parser_of(name)
            usage = parser.format_usage()
            with self.subTest(name):
                self.assertLessEqual(len(usage.splitlines()), 3, usage)
                for action in parser._actions:
                    if action.option_strings and action.required:
                        self.assertIn(action.option_strings[-1], usage)

    def test_a_wrong_command_names_the_one_that_was_meant(self):
        for typed, meant in (("predcit", "gene-finder predict\n"), (__file__, f"gene-finder predict {__file__}\n")):
            err = io.StringIO()
            with self.subTest(typed), patch("sys.argv", ["gene-finder", typed]):
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                    gf_main()
                self.assertEqual(cm.exception.code, 1)
                self.assertIn(f"Did you mean: {meant}", err.getvalue())

    def test_a_typo_names_the_option_that_was_meant(self):
        self.assertIn("--model", self.fail("predict", ["g.fa", "--modle", "c032"]))
        self.assertNotIn("did you mean", self.fail("predict", ["g.fa", "--zzzz"]))


if __name__ == "__main__":
    unittest.main()
