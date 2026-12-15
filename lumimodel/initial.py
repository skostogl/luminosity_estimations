"""Starting beam state for a fill.

LumiModel.initialize(df) takes a time-indexed frame of logging variables (BSRT emittances, BCT intensities, BQM
bunch lengths, crossing angles, beta*). For a prediction, synthetic_beam_data() builds that frame from the config
values; for a replay of a real fill, pass measured data instead.
"""
from datetime import datetime

import numpy as np
import pandas as pd


RING_SLOTS = 3564


def synthetic_beam_data(model, start_time=None, per_bunch=False):
    """Constant beam parameters from the config, one row per time step, starting at start_time (default: now, UTC).
    per_bunch: one value per slot (3564, the same in every slot), for the per-bunch mode; otherwise one value."""
    if start_time is None:
        start_time = datetime.utcnow()
    time_range = pd.date_range(start=pd.Timestamp(start_time), periods=model.time_periods,
                               freq=f'{model.time_step_minutes}min')

    df = pd.DataFrame(index=time_range)
    df['LHC.BSRT.5R4.B1:BUNCH_EMITTANCE_V'] = [_values(model.init_normalized_emittance, per_bunch) for i in range(len(df))]
    df['LHC.BSRT.5R4.B1:BUNCH_EMITTANCE_H'] = [_values(model.init_normalized_emittance, per_bunch) for i in range(len(df))]
    df['LHC.BSRT.5L4.B2:BUNCH_EMITTANCE_V'] = [_values(model.init_normalized_emittance, per_bunch) for i in range(len(df))]
    df['LHC.BSRT.5L4.B2:BUNCH_EMITTANCE_H'] = [_values(model.init_normalized_emittance, per_bunch) for i in range(len(df))]
    df['LHC.BQM.B1:BUNCH_LENGTH_MEAN'] = model.init_bunch_length_s
    df['LHC.BQM.B2:BUNCH_LENGTH_MEAN'] = model.init_bunch_length_s
    df['LHC.BCTFR.A6R4.B1:BUNCH_INTENSITY'] = [_values(model.init_intensity, per_bunch) for i in range(len(df))]
    df['LHC.BCTFR.A6R4.B2:BUNCH_INTENSITY'] = [_values(model.init_intensity, per_bunch) for i in range(len(df))]
    df["LHC.RUNCONFIG:IP1-XING-V-MURAD"] = model.xing_ref
    df["LHC.RUNCONFIG:IP5-XING-H-MURAD"] = model.xing_ref
    df["HX:BETASTAR_IP1"] = 120.
    df["HX:BETASTAR_IP5"] = 120.
    return df


def _values(value, per_bunch):
    return np.full(RING_SLOTS, value) if per_bunch else np.array([value])


def fit_emittance_growth_from_data(model, bunch_family="coll"):
    """When measured emittances are used (use_emittance_data_x/y), replace them by a linear growth with the
    configured rate (ex_extra / ey_extra, um/h) from the initial emittance; the extra blow-up is then set to 0 so
    that it is not applied twice. Runs once, at t = 0, after initialize_t0."""
    if model.use_emittance_data_x == True:
        print("H Emit from fitted data")
        time_in_hours0 = (model.df_init_b1.index - model.df_init_b1.index.min()).total_seconds()/3600.0
        intercept = model.init_normalized_emittance
        emit_evol_b1h = model.ex_extra * time_in_hours0 + intercept
        emit_evol_b2h = model.ex_extra * time_in_hours0 + intercept

        model.ex_extra = 0.0
        model.ex_extra_B1 = 0.0
        model.ex_extra_B2 = 0.0

        model.df_init_b1[f"eh_interp_{bunch_family}"] = _per_bunch_like(model.df_init_b1[f"eh_interp_{bunch_family}"], emit_evol_b1h)
        model.df_init_b2[f"eh_interp_{bunch_family}"] = _per_bunch_like(model.df_init_b2[f"eh_interp_{bunch_family}"], emit_evol_b2h)

    if model.use_emittance_data_y == True:
        print("V Emit from fitted data")
        time_in_hours0 = (model.df_init_b1.index - model.df_init_b1.index.min()).total_seconds()/3600.0
        intercept = model.init_normalized_emittance
        emit_evol_b1v = model.ey_extra * time_in_hours0 + intercept
        emit_evol_b2v = model.ey_extra * time_in_hours0 + intercept

        model.ey_extra = 0.0
        model.ey_extra_B1 = 0.0
        model.ey_extra_B2 = 0.0

        model.df_init_b1[f"ev_interp_{bunch_family}"] = _per_bunch_like(model.df_init_b1[f"ev_interp_{bunch_family}"], emit_evol_b1v)
        model.df_init_b2[f"ev_interp_{bunch_family}"] = _per_bunch_like(model.df_init_b2[f"ev_interp_{bunch_family}"], emit_evol_b2v)


def _per_bunch_like(column, values):
    """One value per time step, as an array with as many entries as the column's arrays (one per bunch)."""
    return [np.full(np.size(current), value) if np.size(current) > 1 else np.array([value])
            for current, value in zip(column, values)]
