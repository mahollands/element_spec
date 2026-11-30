"""
Global parameters and the session (saved ions, current ion, session file)
"""
import json
import os.path
import unittest

from elspec.model import IonModel
from elspec.params import GLOBAL_PARAMS, GlobalParams
from elspec.session import Session
from tests.helpers import TempDirTestCase


class TestGlobalParams(unittest.TestCase):
    def test_defaults_from_specs(self):
        g = GlobalParams()
        for spec in GLOBAL_PARAMS:
            self.assertEqual(getattr(g, spec.name), spec.default)
        self.assertEqual(g.wave, "air")

    def test_from_dict(self):
        g = GlobalParams.from_dict({"Teff": 7000.0, "wave": "vac", "unknown": 1})
        self.assertEqual((g.Teff, g.wave, g.rv), (7000.0, "vac", 0.0))
        self.assertEqual(GlobalParams.from_dict(g.to_dict()), g)


class TestSession(TempDirTestCase):
    def test_new_session(self):
        s = Session.load("s.json")
        self.assertEqual(s.globals, GlobalParams())
        self.assertEqual(s.saved, [])
        self.assertEqual(s.current.to_dict(), IonModel("CaII").to_dict())
        self.assertFalse(s.in_use)

    def test_round_trip(self):
        s = Session("s.json", GlobalParams(Teff=7000.0, scale=0.9))
        s.current = IonModel("MgII", logA=1.0)
        s.save_current()
        s.switch_current("FeII", True)
        s.current.wl = 0.9
        s.write()
        self.assertTrue(s.in_use)
        with open("s.json") as F:
            d = json.load(F)
        self.assertEqual(d["current"], {"ion": "FeII", "emission": True, "logA": 0.0,
                                        "wl": 0.9, "N": 500})
        new = Session.load("s.json")
        self.assertEqual(new.globals, s.globals)
        self.assertEqual([im.to_dict() for im in new.saved],
                         [im.to_dict() for im in s.saved])
        self.assertEqual(new.current.to_dict(), s.current.to_dict())
        self.assertFalse(os.path.exists("s.json.tmp"))

    def test_current_fallback(self):
        saved = [IonModel("CaII", logA=4.0)]
        # Unknown last ion, or none stored: the saved CaII
        for current in [IonModel("XyzII"), None]:
            s = Session("s.json", saved=saved, current=current)
            self.assertEqual((s.current.ion, s.current.logA), ("CaII", 4.0))
            self.assertIsNot(s.current, saved[0])
        # Without a saved CaII: defaults
        s = Session("s.json", current=IonModel("XyzII"))
        self.assertEqual((s.current.ion, s.current.logA), ("CaII", 0.0))

    def test_old_file_without_current(self):
        with open("s.json", "w") as F:
            json.dump({"globals": {"Teff": 8000.0},
                       "ions": [IonModel("FeII", logA=3.0).to_dict()]}, F)
        s = Session.load("s.json")
        self.assertEqual((s.globals.Teff, s.current.ion, len(s.saved)), (8000.0, "CaII", 1))

    def test_saving_editing_removing(self):
        s = Session("s.json")
        s.current.logA = 2.0
        s.save_current()
        s.switch_current("FeII", False)
        self.assertEqual(s.current.logA, 0.0)  # New ion: default abundance
        s.current.logA = 3.0
        s.current.wl = 1.0
        s.save_current()
        self.assertEqual([(im.ion, im.logA) for im in s.saved], [("CaII", 2.0), ("FeII", 3.0)])
        # Saved ions are copies, changed only when saved again
        s.current.logA = 3.5
        self.assertEqual(s.saved[1].logA, 3.0)
        s.save_current()
        self.assertEqual([im.logA for im in s.saved], [2.0, 3.5])  # Replaced in place
        # Switching to a saved ion loads it; to an unsaved one keeps wl
        s.switch_current("CaII", False)
        self.assertEqual((s.current.logA, s.current.wl), (2.0, 0.5))
        s.current.wl = 0.7
        s.switch_current("CaII", True)
        self.assertEqual((s.current.ion, s.current.emission, s.current.logA, s.current.wl),
                         ("CaII", True, 0.0, 0.7))
        s.edit(1)
        self.assertEqual((s.current.ion, s.current.logA), ("FeII", 3.5))
        self.assertIsNot(s.current, s.saved[1])
        self.assertEqual(s.remove(0).ion, "CaII")
        self.assertEqual([im.ion for im in s.saved], ["FeII"])

    def test_shown_saved(self):
        s = Session("s.json", saved=[IonModel("CaII"), IonModel("FeII"), IonModel("MgII")])
        s.saved[2].include = False
        self.assertEqual([im.ion for im in s.shown_saved()], ["FeII"])  # CaII is current
        s.set_all_included(True)
        self.assertEqual([im.ion for im in s.shown_saved()], ["FeII", "MgII"])
        s.set_all_included(False)
        self.assertEqual(s.shown_saved(), [])

    def test_find(self):
        s = Session("s.json", saved=[IonModel("CaII"), IonModel("CaII", emission=True)])
        self.assertTrue(s.find(("CaII", True)).emission)
        self.assertIsNone(s.find(("FeII", False)))


if __name__ == "__main__":
    unittest.main()
