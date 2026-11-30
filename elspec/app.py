"""
Command line handling and program start-up
"""
import argparse
import sys

from .constants import DEFAULT_SESSION
from .params import GLOBAL_PARAMS
from .session import load_session
from .spectrum import Spectrum


def get_args():
    parser = argparse.ArgumentParser(
        prog="element_spec",
        description="Interactive LTE line identification. All model "
        "parameters are set in the window.",
    )
    parser.add_argument(
        "fnames",
        type=str,
        nargs="*",
        help="Text file(s) with columns of wavelength [Å] and flux (further "
        "columns are ignored). Omit to show the models alone.",
    )
    parser.add_argument(
        "--session",
        default=DEFAULT_SESSION,
        help=f"Session file storing saved ions and global parameters "
        f"(default {DEFAULT_SESSION})",
    )
    return parser.parse_args()


def initial_values(session_globals):
    """
    Starting values for the global parameters: from the session file, else
    defaults
    """
    initial = {"wave": session_globals.get("wave", "air")}
    for spec in GLOBAL_PARAMS:
        initial[spec.name] = session_globals.get(spec.name, spec.default)
    return initial


def main():
    args = get_args()
    session_globals, saved, current = load_session(args.session)
    initial = initial_values(session_globals)
    try:
        S = Spectrum.from_files(args.fnames)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(str(err))

    # Imported here so that errors above (and --help) don't wait for Qt
    from .gui import run_gui
    return run_gui(S, bool(args.fnames), initial, saved, args.session, current)
