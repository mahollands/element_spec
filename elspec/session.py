"""
The session file: the saved ion set, the global parameters and the ion last
being edited, stored in the working directory so each data directory keeps
its own.
"""
import json
import os.path

from .model import IonModel


def load_session(fname):
    """
    Returns (global parameters dict, list of saved IonModels, IonModel last
    being edited). These are empty/None if the file does not exist (or, for
    the last ion, if it was not stored).
    """
    if not os.path.exists(fname):
        return {}, [], None
    with open(fname) as F:
        session = json.load(F)
    ions = [IonModel.from_dict(d) for d in session.get("ions", [])]
    current = session.get("current")
    if current is not None:
        current = IonModel.from_dict(current)
    return session.get("globals", {}), ions, current


def write_session(fname, global_params, ions, current=None):
    """
    Write the session (atomically, so an interrupted write can't corrupt it).
    current is the ion being edited, so it can be restored next time.
    """
    session = {
        "globals": global_params,
        "ions": [im.to_dict() for im in ions],
    }
    if current is not None:
        d = current.to_dict()
        del d["include"]  # Only meaningful for saved ions
        session["current"] = d
    tmp = fname + ".tmp"
    with open(tmp, "w") as F:
        json.dump(session, F, indent=2)
    os.replace(tmp, fname)
