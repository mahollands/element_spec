"""
Command line handling and program start-up
"""
import argparse
import sys

from .constants import DEFAULT_SESSION
from .session import Session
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


def main():
    args = get_args()
    session = Session.load(args.session)
    try:
        S = Spectrum.from_files(args.fnames)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(str(err))

    # Imported here so that errors above (and --help) don't wait for Qt
    from .gui import run_gui
    return run_gui(S, session)
