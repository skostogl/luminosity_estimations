"""The collision matrix: head-on partners in each IP, with the fillingpatterns slot conventions."""
import unittest

import numpy as np

from lumimodel.filling import RING_SLOTS, CollisionMatrix


def lhc_like_pattern(trains=((0, 48), (60, 48), (120, 48), (900, 72), (1000, 72), (1790, 72), (2680, 72))):
    """A 3564-slot pattern with trains of 25-ns bunches (start slot, number of bunches)."""
    pattern = np.zeros(RING_SLOTS, dtype=bool)
    for start, n in trains:
        pattern[start:start + n] = True
    return pattern


class CollisionMatrixTest(unittest.TestCase):

    def test_partners_of_slot_zero(self):
        # B1 slot 0 meets B2 slot 0 in IP1/5, 891 in IP2 and 2670 in IP8 (fillingpatterns, bbFunctions.py)
        matrix = CollisionMatrix([0], [0, 891, 2670])
        for ip, b2_slot in [("ip1", 0), ("ip5", 0), ("ip15", 0), ("ip2", 891), ("ip8", 2670)]:
            pairs = matrix.pairs(ip)
            self.assertEqual(len(pairs), 1, ip)
            self.assertEqual(matrix.b2_slots[pairs.b2[0]], b2_slot, ip)

    def test_counts_as_fillingpatterns(self):
        # fillingpatterns: n_coll_ATLAS = sum(b1*b2), n_coll_ALICE = sum(b2*roll(b1, 891)),
        # n_coll_LHCb = sum(b1*roll(b2, 894))
        b1 = lhc_like_pattern()
        b2 = lhc_like_pattern(((0, 48), (60, 48), (130, 48), (900, 72), (1000, 72), (1790, 72), (2600, 72)))
        matrix = CollisionMatrix.from_patterns(b1, b2)
        self.assertEqual(matrix.number_of_collisions("ip1"), np.sum(b1 * b2))
        self.assertEqual(matrix.number_of_collisions("ip2"), np.sum(b2 * np.roll(b1, 891)))
        self.assertEqual(matrix.number_of_collisions("ip8"), np.sum(b1 * np.roll(b2, 894)))
        self.assertGreater(matrix.number_of_collisions("ip8"), 0)

    def test_pairs_are_partners(self):
        b1 = lhc_like_pattern()
        b2 = np.roll(b1, 3)
        matrix = CollisionMatrix.from_patterns(b1, b2)
        for ip, offset in [("ip1", 0), ("ip2", 891), ("ip8", -894)]:
            pairs = matrix.pairs(ip)
            s1, s2 = matrix.b1_slots[pairs.b1], matrix.b2_slots[pairs.b2]
            np.testing.assert_array_equal((s1 + offset) % RING_SLOTS, s2)
            self.assertTrue(np.all(np.diff(s1) > 0), "ordered by B1 slot")
            self.assertEqual(len(np.unique(pairs.b2)), len(pairs), "each B2 bunch at most once per IP")

    def test_full_machine(self):
        matrix = CollisionMatrix(np.arange(RING_SLOTS), np.arange(RING_SLOTS))
        for ip in ("ip1", "ip2", "ip8"):
            self.assertEqual(matrix.number_of_collisions(ip), RING_SLOTS)

    def test_per_bunch_views(self):
        matrix = CollisionMatrix([0, 894, 1788], [0, 894, 1788])
        # IP8: B1 894 meets B2 0, B1 1788 meets B2 894; B1 0 and B2 1788 do not collide in IP8
        np.testing.assert_array_equal(matrix.collides("ip8", 1), [False, True, True])
        np.testing.assert_array_equal(matrix.collides("ip8", 2), [True, True, False])
        np.testing.assert_array_equal(matrix.to_beam("ip8", 2, [10.0, 20.0]), [10.0, 20.0, 0.0])
        self.assertEqual(matrix.summary()["collisions_ip8"], 2)

    def test_rejects_bad_slots(self):
        for b1 in ([], [-1], [RING_SLOTS], [3, 3]):
            with self.assertRaises(ValueError):
                CollisionMatrix(b1, [0])


if __name__ == "__main__":
    unittest.main()
