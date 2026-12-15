"""The interaction points.

IP1 (ATLAS) and IP5 (CMS) are one pair: they share the beta* and crossing-angle knob (model.current_betax/y,
current_xing), mapped to each IP's planes by set_ip15_optics(). IP8 (LHCb) is a single IP, levelled by separation,
included if include_lhcb. Burn-off sums the luminosity per colliding bunch over the IPs in collision.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IP:
    name: str
    experiment: str
    luminosity: str          # model attribute with the IP's luminosity [Hz/m^2]
    colliding_bunches: str   # model attribute with the number of bunches colliding in the IP


IP1 = IP("ip1", "ATLAS", "current_lumi_ATLAS", "number_of_bunches_coll_ip15")
IP5 = IP("ip5", "CMS", "current_lumi_CMS", "number_of_bunches_coll_ip15")
IP8 = IP("ip8", "LHCb", "current_lumi_LHCB", "number_of_bunches_coll_ip8")


def in_collision(model):
    """The IPs in collision, in order."""
    ips = [IP1, IP5]
    if model.include_lhcb:
        ips.append(IP8)
    return ips


def burn_off_luminosity(model, ips):
    """Sum over ips of the luminosity per colliding bunch (averaged over the bunches colliding in each IP),
    added in the order of ips."""
    terms = [getattr(model, ip.luminosity)/getattr(model, ip.colliding_bunches) for ip in ips]
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def burn_off_luminosity_per_bunch(model, ips, beam):
    """Per-bunch mode: for each bunch of beam (1 or 2), the luminosity of its own collisions, summed over the ips
    where it collides. The IP luminosity per pair is the machine-equivalent value (per pair, times the number of
    colliding bunches) divided by the number of colliding bunches, as in burn_off_luminosity."""
    total = 0.0
    for ip in ips:
        per_pair = np.asarray(getattr(model, ip.luminosity))/getattr(model, ip.colliding_bunches)
        total = total + model.collisions.to_beam(ip.name, beam, per_pair)
    return total


def set_ip15_optics(model):
    """The shared IP1/5 beta* and crossing angle, mapped to each IP's planes (ATLAS_crossing, CMS_crossing):
    the smaller beta* in the crossing plane of IP1, the larger one in the crossing plane of IP5."""
    if model.ATLAS_crossing == "V":
        model.current_betax_ip1, model.current_betay_ip1 = sorted([model.current_betax, model.current_betay])
        model.current_xing_ip1_y, model.current_xing_ip1_x = model.current_xing, 0.0
    else:
        model.current_betay_ip1, model.current_betax_ip1 = sorted([model.current_betax, model.current_betay])
        model.current_xing_ip1_x, model.current_xing_ip1_y = model.current_xing, 0.0

    if model.CMS_crossing == "H":
        model.current_betax_ip5, model.current_betay_ip5 = sorted([model.current_betax, model.current_betay],
                                                                  reverse=True)
        model.current_xing_ip5_x, model.current_xing_ip5_y = model.current_xing, 0.0
    else:
        model.current_betay_ip5, model.current_betax_ip5 = sorted([model.current_betax, model.current_betay],
                                                                  reverse=True)
        model.current_xing_ip5_y, model.current_xing_ip5_x = model.current_xing, 0.0


def ip8_luminosity(model):
    return model.Lumi_integrals(model.number_of_bunches_coll_ip8,
                                betax=model.current_betax_ip8,
                                betay=model.current_betay_ip8,
                                x=model.current_on_sep8_x,
                                px=model.current_xing_ip8_x/2.,
                                y=model.current_on_sep8_y,
                                py=model.current_xing_ip8_y/2., verbose=False, ip="ip8")
