"""Read an LPC filling scheme json (bunchArrays.json) into arrays of 3564 slots.

The json has schemebeam1 / schemebeam2 (3564 entries, 1 = filled) and the lists collsIP1/5, collsIP2, collsIP8 given as
RF bucket numbers of the B1 bunches that collide in that IP:  bucket = 10 * slot + 1.

Checked on 25ns_2760b_2748_2492_2574_288bpi_13inj_4x72b: the IP1/5 colliding slots are exactly the slots filled in both
beams (2748 of the 2760 bunches of each beam; B1 slots 12-23 and B2 slots 0-11 do not collide in IP1/5).
The IP8 partner of a B1 bunch is not in the same slot and is not extracted here.
"""
import json

import numpy as np

N_SLOTS = 3564


def _slots(buckets):
    buckets = np.asarray(buckets)
    assert ((buckets - 1) % 10 == 0).all(), "bucket numbers are expected to be 10 * slot + 1"
    return (buckets - 1) // 10


def _as_array(slots):
    arr = np.zeros(N_SLOTS, dtype=int)
    arr[slots] = 1
    return arr


def load_lpc_json(path):
    d = json.load(open(path))
    b1 = np.array(d["schemebeam1"], dtype=int)
    b2 = np.array(d["schemebeam2"], dtype=int)
    assert len(b1) == len(b2) == N_SLOTS
    ip15 = _as_array(_slots(d["collsIP1/5"]))
    assert ((b1 & b2) == ip15).all(), "IP1/5 colliding slots are expected to be the slots filled in both beams"
    return dict(
        name=d.get("schemeName", ""),
        beam1=b1, beam2=b2,                      # filled slots of each beam
        ip15=ip15,                               # slots colliding in IP1/5 (same slot in B1 and B2)
        ip2_b1=_as_array(_slots(d["collsIP2"])),  # B1 slots colliding in IP2
        ip8_b1=_as_array(_slots(d["collsIP8"])),  # B1 slots colliding in IP8
        noncoll_ip15_b1=np.where(b1 & (1 - ip15))[0],
        noncoll_ip15_b2=np.where(b2 & (1 - ip15))[0],
    )


def ip8_pairs(lpc, slots):
    """IP8 collision pairs among the bunches of a run, using the fillingpatterns beam-beam schedule.

    slots: sorted slots of the bunches that are run (the bunches colliding in IP1/5, same slots in both beams).
    Returns (i, j): index arrays into `slots`; B1 bunch slots[i[k]] collides in IP8 with B2 bunch slots[j[k]].
    Pairs whose partner is not in `slots` are dropped. For this scheme the B2 partner of B1 slot s is slot s - 894 (mod 3564).
    """
    if "_ip8_schedule" not in lpc:
        import fillingpatterns as fp

        patt = fp.FillingPattern(lpc["beam1"].tolist(), lpc["beam2"].tolist())
        patt.compute_beam_beam_schedule(n_lr_per_side=21)
        sched = patt.b1.bb_schedule
        coll = sched[sched["collides in LHCB"] == True]
        lpc["_ip8_schedule"] = (np.array(coll.index).astype(int), coll["HO partner in LHCB"].astype(int).values)
    b1_slot, b2_slot = lpc["_ip8_schedule"]
    position = {int(s): k for k, s in enumerate(slots)}
    pairs = [(position[a], position[b]) for a, b in zip(b1_slot, b2_slot) if a in position and b in position]
    i, j = (np.array(x, dtype=int) for x in zip(*pairs)) if pairs else (np.array([], dtype=int),) * 2
    return i, j
