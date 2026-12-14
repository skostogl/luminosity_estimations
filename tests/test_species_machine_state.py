"""Species, Machine and BeamState: defaults equal to the constants that used to be hard-coded in LumiModel, and the
old per-beam attribute names read and write model.beams."""
import unittest
from pathlib import Path

import numpy as np

from lumimodel import machine, species
from lumimodel.model import LumiModel
from lumimodel.state import LEGACY_NAMES, BeamState

REPO = Path(__file__).resolve().parents[1]


class SpeciesTest(unittest.TestCase):
    def test_default_is_proton_with_todays_mass(self):
        proton = species.from_config({})
        self.assertEqual(proton, species.PROTON)
        self.assertEqual((proton.charge, proton.mass_GeV), (1, 0.93828))
        self.assertEqual(proton.gamma(7000.0), 7000.0/0.93828)

    def test_named_and_custom_species(self):
        self.assertEqual(species.from_config({"species": "proton"}), species.PROTON)
        pb = species.from_config({"species": {"name": "Pb208", "charge": 82, "mass_GeV": 193.6872729}})
        self.assertFalse(pb.is_proton)
        self.assertAlmostEqual(pb.gamma(6800.0), 6800.0*82/193.6872729)

    def test_rejects_unknown_or_incomplete_species(self):
        with self.assertRaises(ValueError):
            species.from_config({"species": "deuteron"})
        with self.assertRaises(ValueError):
            species.from_config({"species": {"name": "Pb208", "charge": 82}})
        with self.assertRaises(ValueError):
            species.from_config({"species": {"name": "proton", "mas_GeV": 1.0}})


class MachineTest(unittest.TestCase):
    def test_default_is_todays_lhc(self):
        lhc = machine.from_config({}, species.PROTON)
        self.assertEqual((lhc.frev_Hz, lhc.circumference_m, lhc.harmonic, lhc.slip_factor, lhc.U0_GeV),
                         (11245.5, 26658.8832, 35640, 0.0003481167216, 5.945310143e-06))

    def test_damping_times_as_before(self):
        expected = {6500.0: (64.7*3600, 32.35*3600), 6800.0: (56.5*3600, 28.25*3600),
                    7000.0: (51.8*3600, 25.9*3600), 450.0: (194970.7772*3600.0, 97485.38859*3600.0)}
        for energy, times in expected.items():
            self.assertEqual(machine.LHC.sr_damping_times_s(energy, species.PROTON), times)
        self.assertEqual(machine.LHC.sr_damping_times_s(5360.0, species.PROTON), (None, None))

    def test_ions_need_their_own_values(self):
        pb = species.Species("Pb208", 82, 193.6872729)
        with self.assertRaises(ValueError):
            machine.from_config({}, pb)
        with self.assertRaises(ValueError):
            machine.LHC.sr_damping_times_s(6800.0, pb)
        self.assertEqual(machine.from_config({"machine": {"U0_GeV": 1e-5}}, pb).U0_GeV, 1e-5)

    def test_override_and_unknown_settings(self):
        self.assertEqual(machine.from_config({"machine": {"harmonic": 35000}}, species.PROTON).harmonic, 35000)
        with self.assertRaises(ValueError):
            machine.from_config({"machine": {"frev": 1.0}}, species.PROTON)


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LumiModel(config_path=str(REPO / "config_2041.yaml"))

    def test_constants_as_before(self):
        m = self.model
        self.assertEqual((m.frev, m.E0, m.etap, m.circ, m.h, m.nc, m.U0),
                         (11245.5, 0.93828, 0.0003481167216, 26658.8832, 35640, 1, 5.945310143e-06))
        self.assertEqual(m.gamma, m.En/0.93828)

    def test_legacy_names_read_and_write_beams(self):
        m = self.model
        for pattern, name in LEGACY_NAMES.items():
            for index in (0, 1):
                legacy = pattern.format(beam=index + 1)
                value = np.array([index + 0.5])
                setattr(m, legacy, value)
                self.assertIs(getattr(m.beams[index], name), value, legacy)
                self.assertIs(getattr(m, legacy), value, legacy)
        self.assertIsInstance(m.beams[0], BeamState)
        self.assertIsNot(m.beams[0], m.beams[1])


if __name__ == "__main__":
    unittest.main()
