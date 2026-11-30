"""
The session: the global parameters, the saved ion set and the ion being
edited. It is stored in a file in the working directory, so each data
directory keeps its own.
"""
import json
import os.path

from .constants import INITIAL_ION
from .linelist import available_ions
from .model import IonModel
from .params import GlobalParams, ION_DEFAULTS


class Session:
    """
    globals: GlobalParams
    saved: list of saved IonModels (at most one per IonModel.key)
    current: the IonModel being edited. If None (or an ion no longer in the
        line list), INITIAL_ION is used: its saved version if there is one,
        else defaults.
    fname: the session file
    """
    def __init__(self, fname, globals=None, saved=(), current=None):
        self.fname = fname
        self.globals = globals if globals is not None else GlobalParams()
        self.saved = list(saved)
        if current is None or current.ion not in available_ions():
            saved_initial = self.find((INITIAL_ION, False))
            if saved_initial is not None:
                current = saved_initial.copy()
            else:
                current = IonModel(INITIAL_ION)
        self.current = current

    # .........................................................................
    # File

    @classmethod
    def load(cls, fname):
        """
        Read a session file, or start a new session if it does not exist
        """
        if not os.path.exists(fname):
            return cls(fname)
        with open(fname) as F:
            d = json.load(F)
        current = d.get("current")
        return cls(
            fname,
            GlobalParams.from_dict(d.get("globals", {})),
            [IonModel.from_dict(im) for im in d.get("ions", [])],
            IonModel.from_dict(current) if current is not None else None,
        )

    def to_dict(self):
        current = self.current.to_dict()
        del current["include"]  # Only meaningful for saved ions
        return {
            "globals": self.globals.to_dict(),
            "ions": [im.to_dict() for im in self.saved],
            "current": current,
        }

    def write(self):
        """
        Write the session file (atomically, so an interrupted write can't
        corrupt it)
        """
        tmp = self.fname + ".tmp"
        with open(tmp, "w") as F:
            json.dump(self.to_dict(), F, indent=2)
        os.replace(tmp, self.fname)

    @property
    def in_use(self):
        """
        Whether there is anything worth keeping: saved ions, or an existing
        session file. (A file is not created just for the global parameters.)
        """
        return bool(self.saved) or os.path.exists(self.fname)

    # .........................................................................
    # Saved ions and the current ion

    def find(self, key):
        """
        The saved IonModel with the given key (ion, emission), or None
        """
        for im in self.saved:
            if im.key == key:
                return im
        return None

    def shown_saved(self):
        """
        The saved ions to include in the combined model: those ticked, other
        than the one being edited (which is shown separately)
        """
        return [im for im in self.saved
                if im.include and im.key != self.current.key]

    def save_current(self):
        """
        Add (a copy of) the current ion to the saved ions, replacing any saved
        version of it. Returns the saved copy.
        """
        im = self.current.copy()
        im.include = True
        for i, other in enumerate(self.saved):
            if other.key == im.key:
                self.saved[i] = im
                break
        else:
            self.saved.append(im)
        return im

    def remove(self, i):
        """
        Remove and return saved ion i
        """
        return self.saved.pop(i)

    def edit(self, i):
        """
        Make saved ion i the current one (a copy, so the saved version only
        changes when saved again)
        """
        self.current = self.saved[i].copy()

    def switch_current(self, ion, emission):
        """
        Change the current ion. If it is saved, its saved version is loaded;
        otherwise the abundance starts at its default, and the other per-ion
        parameters carry over.
        """
        saved = self.find((ion, emission))
        if saved is not None:
            self.current = saved.copy()
        else:
            self.current.ion = ion
            self.current.emission = emission
            self.current.logA = ION_DEFAULTS["logA"]

    def set_all_included(self, include):
        for im in self.saved:
            im.include = include
