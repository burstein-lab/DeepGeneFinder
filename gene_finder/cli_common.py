"""One spelling for the options the commands share.

Three conventions, so that what you learn on one command carries to the next:

* ``-o`` is where the output goes - ``--output-dir`` when that is a directory, ``--output`` when it is one file or
  the base of a set of files.
* ``--model NAME`` names a shipped model and ``--ckpt PATH`` is any checkpoint; they are exclusive, and a command
  that loads a model takes both.
* An option that was spelled differently before is gone, but still known: it fails with the name of the option
  that replaced it instead of argparse's "unrecognized arguments", and stays out of ``--help``.

``--help`` shows what a run usually sets. An option marked :func:`expert` works like any other and is listed by
``--help-all``.
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import textwrap

__all__ = [
    "GENETIC_CODES",
    "genetic_code",
    "at_least",
    "checkpoint",
    "device_name",
    "output_dir",
    "output_file",
    "removed_option",
    "expert",
    "show_expert",
    "add_model_or_ckpt",
    "resolved_ckpt",
    "finish",
]

REMOVED_IN = "0.3.0"

# What --genetic-code takes in the commands that call genes.
GENETIC_CODES = ("contig", "file", "11", "4", "15", "25")


def genetic_code(value: str) -> str:
    """The ``type`` of ``--genetic-code``: ``auto``, what ``file`` was called before 0.3.0, names its replacement."""
    if value == "auto":
        raise argparse.ArgumentTypeError(f"auto was renamed in {REMOVED_IN}; use file (one table for the whole file)")
    return value


def at_least(least: int):
    """An argparse ``type``: a whole number no smaller than ``least``."""

    def number(value: str) -> int:
        n = int(value)
        if n < least:
            raise argparse.ArgumentTypeError(f"must be {least} or more, got {n}")
        return n

    number.__name__ = "int"  # argparse names it in "invalid int value"
    return number


def device_name(value: str) -> str:
    """The ``type`` of ``--device``: a bare GPU number, as ``deploy`` and nvidia-smi write it, is that CUDA device."""
    return f"cuda:{int(value)}" if value.isdecimal() else value


def output_dir(path: str, flag: str = "-o") -> str:
    """Make the directory ``flag`` names, before the work: a run must not end by finding it has nowhere to write.

    ``flag`` is the option as it was typed, for the commands whose output is not ``-o`` (``--save-thresholds``,
    ``--out-det``): an error names what the reader can go and change.
    """
    try:
        os.makedirs(path, exist_ok=True)
    except FileExistsError:
        raise SystemExit(f"Error: {flag} {path}: is a file, not a directory") from None
    except OSError as e:
        raise SystemExit(f"Error: {flag} {path}: {e.strerror}") from None
    if not os.access(path, os.W_OK):
        raise SystemExit(f"Error: {flag} {path}: the directory is not writable")
    return path


def output_file(path: str, flag: str = "-o") -> str:
    """:func:`output_dir` for a command that writes one file: its directory is made, and it can be written."""
    if os.path.isdir(path):
        raise SystemExit(f"Error: {flag} {path}: is a directory, not a file")
    output_dir(os.path.dirname(os.path.abspath(path)), flag)
    if os.path.exists(path) and not os.access(path, os.W_OK):
        raise SystemExit(f"Error: {flag} {path}: the file is not writable")
    return path


class _Removed(argparse.Action):
    """A spelling that is gone: it fails naming what replaced it, rather than 'unrecognized arguments'."""

    def __init__(self, option_strings, dest, instead, **kw):
        self.instead = instead
        super().__init__(option_strings, dest=argparse.SUPPRESS, nargs="?", default=argparse.SUPPRESS, **kw)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} was removed in {REMOVED_IN}; use {self.instead}")


def removed_option(parser, *flags, instead: str) -> None:
    """Keep ``flags`` known, with a value or without, so that an older command line fails with the option to use."""
    parser.add_argument(*flags, action=_Removed, instead=instead, help=argparse.SUPPRESS, metavar="")


def expert(action):
    """Mark an option as one a normal run leaves alone: it works, and ``--help-all`` rather than ``--help`` lists it."""
    action.expert_help = True
    return action


def show_expert(parser) -> None:
    """Put the help of the :func:`expert` options back, as ``--help-all`` prints it."""
    for action in parser._actions:
        if getattr(action, "expert_help", None):
            action.help = action.expert_help


class _HelpAll(argparse.Action):
    """``--help-all``: ``--help`` with the expert options in it."""

    def __call__(self, parser, namespace, values, option_string=None):
        show_expert(parser)
        parser.print_help()
        parser.exit()


def add_model_or_ckpt(
    parser,
    *,
    dest: str | None = None,
    nargs=None,
    ckpt_default=None,
    ckpt_help: str = "",
    required: bool = False,
    suppress_defaults: bool = False,
    with_model: bool = True,
):
    """``--model NAME | --ckpt PATH``: a shipped model, or any checkpoint. Returns the exclusive group.

    Every command that loads a model goes through here, so the two options are spelled, named and described the
    same way wherever they appear. ``dest`` and ``nargs`` keep a command's own variable and arity; ``required``
    makes one of the two mandatory; ``with_model`` drops ``--model`` for a command that takes several checkpoints.
    """
    from gene_finder.utils.default_paths import DEFAULT_MODEL, PRESETS

    default = argparse.SUPPRESS if suppress_defaults else None
    ckpt_kw = {"dest": dest} if dest else {}
    if nargs:
        ckpt_kw["nargs"] = nargs
    if not with_model:
        parser.add_argument(
            "--ckpt",
            metavar="PATH",
            required=required,
            default=argparse.SUPPRESS if suppress_defaults else ckpt_default,
            help=ckpt_help or "Path to a model checkpoint (.pt). Default: the bundled model.",
            **ckpt_kw,
        )
        return parser
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument(
        "--model",
        metavar="NAME",
        default=default,
        help=f"A shipped model by name: {DEFAULT_MODEL} (the default) or a speed preset, {', '.join(PRESETS)} "
        f"(fastest last; also as {DEFAULT_MODEL}_fast_<preset>). Which to choose: the model card.",
    )
    group.add_argument(
        "--ckpt",
        metavar="PATH",
        default=argparse.SUPPRESS if suppress_defaults else ckpt_default,
        help=ckpt_help or "Path to a model checkpoint (.pt). Default: the bundled model.",
        **ckpt_kw,
    )
    return group


# What a value is, rather than the option's own name shouted back: argparse's default metavar for --tune-dir is
# TUNE_DIR, which tells a reader nothing. These say what to put there.
_BY_TYPE = {int: "N", float: "F"}
_BY_DEST = {"device": "DEV", "seed": "N", "workers": "N", "threads": "N", "genomes": "DIR", "report": "PATH"}
_PATH_SUFFIX = ("_path", "_file", "_ckpt", "_bin", "_json", "_cache", "_sidecar", "_map", "_infer", "thresholds")


def _short_metavar(action) -> str | None:
    """A short name for the value of ``action``, or None to leave argparse's alone."""
    if action.metavar or action.choices or not action.option_strings or action.nargs == 0:
        return None
    if action.dest in _BY_DEST:
        return _BY_DEST[action.dest]
    if action.type in _BY_TYPE:
        return _BY_TYPE[action.type]
    if action.dest.endswith("_dir") or action.dest in ("dir", "partial_assets"):
        return "DIR"
    if action.dest.endswith(_PATH_SUFFIX):
        return "PATH"
    return None


def _spelled(action) -> str:
    """``--ckpt PATH``: an option as a usage line shows it, under its long name."""
    flag = next((f for f in action.option_strings if f.startswith("--")), action.option_strings[0])
    value = action.metavar or ("{%s}" % ",".join(map(str, action.choices)) if action.choices else None)
    return f"{flag} {value}" if value and action.nargs != 0 else flag


def _short_usage(parser) -> str:
    """What must be typed, and ``[options]`` for the rest: argparse's own usage lists every option, a screenful that
    pushes the one line saying what went wrong out of sight."""
    parts, grouped = [parser.prog, "[options]"], set()
    for group in parser._mutually_exclusive_groups:
        if group.required:
            parts.append(f"({' | '.join(_spelled(a) for a in group._group_actions)})")
            grouped.update(map(id, group._group_actions))
    parts += [_spelled(a) for a in parser._actions if a.option_strings and a.required and id(a) not in grouped]
    parts += [a.metavar or a.dest for a in parser._actions if not a.option_strings]
    # argparse wraps its own usage but prints a given one as it is; "usage: " takes the first 7 columns
    lines = textwrap.wrap(" ".join(parts), 72, break_long_words=False, break_on_hyphens=False)
    return "\n       ".join(lines).replace("%", "%%")


def _suggest_on_typo(parser) -> None:
    """``unrecognized arguments: --modle`` also names the option that was probably meant."""
    known = [f for a in parser._actions if not isinstance(a, _Removed) for f in a.option_strings if f[:2] == "--"]
    error = parser.error

    def suggesting(message):
        head = "unrecognized arguments: "
        if message.startswith(head):
            typed = [word.split("=")[0] for word in message[len(head) :].split() if word.startswith("--")]
            meant = [m for word in typed for m in difflib.get_close_matches(word, known, n=1, cutoff=0.7)]
            if meant:
                message += f" (did you mean {', '.join(dict.fromkeys(meant))}?)"
        error(message)

    parser.error = suggesting


def _as_a_sentence(text: str) -> str:
    """An option's help as every other one reads: a capital where it starts, a full stop where it ends, and one
    spelling of a default, whether this one was written by hand or added below.

    A first word that is not a plain word is left as it is: a flag, a path, a variable (``$DGF_EVAL_DIR``,
    ``dgf_infer``, ``v3_bundle.json``) is spelled the way it is typed. A hyphenated word is one ("held-out").
    """
    text = re.sub(r"\(default (?!:)", "(default: ", text.strip())  # as finish() writes the ones it adds
    if re.fullmatch(r"[a-z][a-z0-9/-]*", text.split(" ", 1)[0]):
        text = text[0].upper() + text[1:]
    return text if text[-1:] in ".!?" else f"{text}."


def finish(parser):
    """The last line of a ``build_parser``: say what each option does when left out, name its value, and shorten the
    usage line.

    What a command does by default is what a reader most often came to ``--help`` for, and writing that beside
    fifty options by hand is how the two drift apart.
    """
    for action in parser._actions:
        if isinstance(action.help, str) and action.help is not argparse.SUPPRESS:
            action.help = _as_a_sentence(action.help)
    for action in parser._actions:
        short = _short_metavar(action)
        if short and action.help not in (None, argparse.SUPPRESS):
            action.metavar = short
    for action in parser._actions:
        if not action.option_strings or action.help in (None, argparse.SUPPRESS):
            continue
        if isinstance(action, (argparse._HelpAction, argparse._VersionAction, argparse.BooleanOptionalAction)):
            continue
        if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            continue  # a switch: its help says what turning it on does, and off is the absence of it
        if action.default is None or action.default is False or action.default is argparse.SUPPRESS:
            continue  # by identity: 0 == False, and a default of 0 is one to state
        if "default" in action.help.lower():
            continue
        text, stop = action.help.rstrip(), ""
        if text.endswith("."):  # inside the sentence, not after it
            text, stop = text[:-1], "."
        action.help = f"{text} (default: %(default)s){stop}"
    if any(getattr(action, "expert_help", None) for action in parser._actions):
        parser.add_argument("--help-all", action=_HelpAll, nargs=0, dest=argparse.SUPPRESS, default=argparse.SUPPRESS,
                            help="Show this message with the expert options too, and exit.")  # fmt: skip
        for action in parser._actions:
            if getattr(action, "expert_help", None):
                action.expert_help, action.help = action.help, argparse.SUPPRESS
    parser.usage = parser.usage or _short_usage(parser)
    _suggest_on_typo(parser)
    return parser


def checkpoint(path: str, flag: str = "--ckpt") -> str:
    """``path`` if it is a file a command can load, else exit.

    For a command that loads the checkpoint later than it starts (``deploy`` builds first, ``tune-reranker`` scores
    genomes per checkpoint): elsewhere the loader itself says it, at the first thing a run does.
    """
    if not os.path.exists(path):
        raise SystemExit(f"Error: {flag} {path}: no such file")
    if not os.path.isfile(path):
        raise SystemExit(f"Error: {flag} {path}: is a directory, not a checkpoint (.pt)")
    return path


def resolved_ckpt(args, default: str | None = None) -> str | None:
    """The checkpoint a command should load: ``--model NAME`` resolved to its file, else ``--ckpt``, else ``default``."""
    name = getattr(args, "model", None)
    if name:
        from gene_finder.utils.default_paths import model_ckpt

        try:
            return model_ckpt(name)
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(f"Error: {e}") from None
    return getattr(args, "ckpt", None) or default
