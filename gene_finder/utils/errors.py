"""Errors that are the input's fault, not the program's: ``gene-finder`` prints them as one line, without a traceback."""


class CheckpointFormatError(ValueError):
    """A file given as a checkpoint that is not one."""
