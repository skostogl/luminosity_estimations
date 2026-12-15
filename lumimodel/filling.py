"""Collision matrix: which bunches of the two beams collide head-on in each IP.

The LHC has 3564 25-ns slots. With the usual numbering of the slots (as in fillingpatterns, bbFunctions.py):

    IP1, IP5: B1 slot i meets B2 slot i
    IP2:      B1 slot i meets B2 slot i + 891
    IP8:      B1 slot i meets B2 slot i - 894   (= i + 2670)

(all modulo 3564). A bunch pair collides in an IP if both slots are filled.
"""
from dataclasses import dataclass

import numpy as np

RING_SLOTS = 3564
B2_SLOT_OFFSET = {"ip1": 0, "ip5": 0, "ip2": 891, "ip8": -894}
IPS = tuple(B2_SLOT_OFFSET)


@dataclass(frozen=True)
class Pairs:
    """The bunch pairs colliding in one IP, ordered by B1 slot. b1[k] and b2[k] are the positions of the k-th pair's
    bunches in each beam's list of bunches (CollisionMatrix.b1_slots / b2_slots)."""
    b1: np.ndarray
    b2: np.ndarray

    def __len__(self):
        return len(self.b1)


class CollisionMatrix:
    """The colliding bunch pairs in every IP, for the filled slots of each beam."""

    def __init__(self, b1_slots, b2_slots):
        self.b1_slots = _slots(b1_slots, "B1")
        self.b2_slots = _slots(b2_slots, "B2")
        position_b2 = np.full(RING_SLOTS, -1)
        position_b2[self.b2_slots] = np.arange(len(self.b2_slots))
        self._pairs = {}
        for ip, offset in B2_SLOT_OFFSET.items():
            partner = position_b2[(self.b1_slots + offset) % RING_SLOTS]
            collides = partner >= 0
            self._pairs[ip] = Pairs(b1=np.flatnonzero(collides), b2=partner[collides])

    @classmethod
    def from_patterns(cls, pattern_b1, pattern_b2):
        """From two 3564-slot patterns (True, 1 or an intensity > 0 where the slot is filled)."""
        return cls(np.flatnonzero(np.asarray(pattern_b1) > 0), np.flatnonzero(np.asarray(pattern_b2) > 0))

    def pairs(self, ip):
        """The colliding pairs in ip ('ip1', 'ip2', 'ip5', 'ip8'; 'ip15' is the same as 'ip1')."""
        return self._pairs["ip1" if ip == "ip15" else ip]

    def number_of_collisions(self, ip):
        return len(self.pairs(ip))

    def collides(self, ip, beam):
        """For each bunch of beam (1 or 2): does it collide in ip?"""
        slots = self.b1_slots if beam == 1 else self.b2_slots
        mask = np.zeros(len(slots), dtype=bool)
        pairs = self.pairs(ip)
        mask[pairs.b1 if beam == 1 else pairs.b2] = True
        return mask

    def to_beam(self, ip, beam, values_per_pair, fill=0.0):
        """Values per colliding pair in ip, placed at each bunch of beam (fill for the bunches not colliding)."""
        slots = self.b1_slots if beam == 1 else self.b2_slots
        out = np.full(len(slots), fill, dtype=float)
        pairs = self.pairs(ip)
        out[pairs.b1 if beam == 1 else pairs.b2] = values_per_pair
        return out

    def summary(self):
        return {"bunches_b1": len(self.b1_slots), "bunches_b2": len(self.b2_slots),
                **{f"collisions_{ip}": self.number_of_collisions(ip) for ip in ("ip1", "ip2", "ip8")}}


def _slots(slots, beam):
    slots = np.asarray(slots, dtype=int).ravel()
    if slots.size == 0:
        raise ValueError(f"No filled slots in {beam}")
    if slots.min() < 0 or slots.max() >= RING_SLOTS:
        raise ValueError(f"{beam} slots must be in 0..{RING_SLOTS - 1}")
    if len(np.unique(slots)) != len(slots):
        raise ValueError(f"{beam} slots repeated")
    return np.sort(slots)
