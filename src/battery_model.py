"""
Battery energy-arbitrage dispatch model (perfect price foresight).

Units
-----
Power in kW, energy in kWh, prices in $/MWh, money in $.
The model is hourly: one time step = one hour, so kW and kWh per step are
numerically equal.

Formulation (step k = 0 .. N-1, eta_c = eta_d = sqrt(round-trip efficiency))
-------------------------------------------------------------------------------
    S[k] = S[k-1] + eta_c * Ein[k] - Eout[k] / eta_d      (S[-1] = initial SOC)
    0 <= S[k] <= capacity
    0 <= Ein[k] <= max charge power,  0 <= Eout[k] <= max discharge power
    S[N-1] >= terminal SOC                                   (default: initial)
    discharge throughput limit per 24 h (rolling window or calendar day)
    optional binary: no simultaneous charge and discharge

Ein / Eout are energy at the grid connection (AC side); S is energy stored.
"""
from dataclasses import dataclass, replace
from typing import Optional, Union

import numpy as np
import pandas as pd
from pyomo.environ import (
    Binary,
    ConcreteModel,
    Constraint,
    NonNegativeReals,
    Objective,
    Param,
    RangeSet,
    SolverFactory,
    TerminationCondition,
    Var,
    maximize,
    value,
)

STEPS_PER_DAY = 24
DEFAULT_SOLVERS = ("appsi_highs", "highs", "glpk", "cbc")


@dataclass(frozen=True)
class BatteryParams:
    """Battery design inputs (defaults are the original assignment's)."""

    max_charge_kw: float = 100.0
    max_discharge_kw: float = 100.0
    energy_capacity_kwh: float = 200.0
    round_trip_efficiency: float = 0.85
    # Max energy discharged in 24 h; None disables the limit.
    max_daily_discharge_kwh: Optional[float] = 200.0
    # State of energy at the start; None = half of capacity.
    initial_soc_kwh: Optional[float] = None
    # Wear cost charged per kWh discharged ($/kWh); 0 = no degradation cost.
    degradation_cost_per_kwh: float = 0.0

    def __post_init__(self):
        if not 0 < self.round_trip_efficiency <= 1:
            raise ValueError("round_trip_efficiency must be in (0, 1]")
        for name in ("max_charge_kw", "max_discharge_kw", "energy_capacity_kwh"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        soc = self.initial_soc_kwh
        if soc is not None and not 0 <= soc <= self.energy_capacity_kwh:
            raise ValueError("initial_soc_kwh must be within [0, capacity]")

    @property
    def start_soc(self) -> float:
        if self.initial_soc_kwh is None:
            return self.energy_capacity_kwh / 2
        return self.initial_soc_kwh


def get_solver(name: Optional[str] = None):
    """Return the named solver, or the first available of DEFAULT_SOLVERS."""
    names = (name,) if name else DEFAULT_SOLVERS
    for n in names:
        solver = SolverFactory(n)
        try:
            if solver.available(exception_flag=False):
                return solver
        except Exception:  # some plugins raise instead of returning False
            continue
    raise RuntimeError(
        f"No LP solver found (tried {', '.join(names)}). "
        "Install HiGHS with `pip install highspy`."
    )


def optimize(
    df: pd.DataFrame,
    params: Optional[BatteryParams] = None,
    daily_limit: str = "rolling",
    terminal_soc: Union[str, float, None] = "initial",
    prevent_simultaneous: Optional[bool] = None,
    solver: Optional[str] = None,
) -> pd.DataFrame:
    """
    Optimise battery charge/discharge against hourly prices.

    Parameters
    ----------
    df : DataFrame
        Hourly rows in time order with columns ``lbmp`` ($/MWh) and
        ``time_stamp``; an ``hour`` column is carried through if present.
    params : BatteryParams, optional
        Battery inputs; defaults to the original assignment.
    daily_limit : {"rolling", "calendar"}
        "rolling": every 24 consecutive hours; "calendar": each calendar day.
    terminal_soc : "initial", float or None
        Minimum state of energy at the end: "initial" (default) returns the
        battery to where it started, a number sets kWh, None leaves it free.
    prevent_simultaneous : bool, optional
        Forbid charging and discharging in the same hour (adds binaries).
        None (default) turns it on only when a price is negative, the only
        case where doing both at once can pay.
    solver : str, optional
        Pyomo solver name; default is the first of DEFAULT_SOLVERS available.

    Returns
    -------
    DataFrame
        Per hour: Ein, Eout (kWh), charge_state (kWh at the start of the
        hour), soc_end (kWh at the end), lbmp, revenue, charge_cost,
        degradation_cost and profit ($).
    """
    p = params or BatteryParams()
    if daily_limit not in ("rolling", "calendar"):
        raise ValueError("daily_limit must be 'rolling' or 'calendar'")
    df = df.reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise ValueError("df is empty")
    prices = df["lbmp"].to_numpy(dtype=float)
    if prevent_simultaneous is None:
        prevent_simultaneous = bool((prices < 0).any())

    if terminal_soc == "initial":
        end_soc = p.start_soc
    elif terminal_soc is None:
        end_soc = 0.0
    else:
        end_soc = float(terminal_soc)
    if not 0 <= end_soc <= p.energy_capacity_kwh:
        raise ValueError("terminal_soc must be within [0, capacity]")

    eta_c = eta_d = np.sqrt(p.round_trip_efficiency)

    m = ConcreteModel()
    m.K = RangeSet(0, n - 1)
    m.price = Param(m.K, initialize=dict(enumerate(prices / 1000.0)))  # $/kWh
    m.Ein = Var(m.K, bounds=(0, p.max_charge_kw))
    m.Eout = Var(m.K, bounds=(0, p.max_discharge_kw))
    m.S = Var(m.K, bounds=(0, p.energy_capacity_kwh))

    def balance(m, k):
        prev = p.start_soc if k == 0 else m.S[k - 1]
        return m.S[k] == prev + eta_c * m.Ein[k] - m.Eout[k] / eta_d

    m.balance = Constraint(m.K, rule=balance)
    m.terminal = Constraint(expr=m.S[n - 1] >= end_soc)

    if p.max_daily_discharge_kwh is not None:
        if daily_limit == "rolling":
            # Every full 24-step window; with fewer steps, the whole horizon.
            starts = range(0, max(n - STEPS_PER_DAY, 0) + 1)
            windows = [range(s, min(s + STEPS_PER_DAY, n)) for s in starts]
        else:
            days = pd.to_datetime(df["time_stamp"]).dt.normalize()
            windows = [list(idx) for idx in df.groupby(days).indices.values()]
        m.W = RangeSet(0, len(windows) - 1)
        m.daily = Constraint(
            m.W,
            rule=lambda m, w: sum(m.Eout[k] for k in windows[w])
            <= p.max_daily_discharge_kwh,
        )

    if prevent_simultaneous:
        m.charging = Var(m.K, domain=Binary)
        m.no_sim_in = Constraint(
            m.K, rule=lambda m, k: m.Ein[k] <= p.max_charge_kw * m.charging[k]
        )
        m.no_sim_out = Constraint(
            m.K,
            rule=lambda m, k: m.Eout[k] <= p.max_discharge_kw * (1 - m.charging[k]),
        )

    m.objective = Objective(
        expr=sum(
            m.price[k] * (m.Eout[k] - m.Ein[k])
            - p.degradation_cost_per_kwh * m.Eout[k]
            for k in m.K
        ),
        sense=maximize,
    )

    result = get_solver(solver).solve(m)
    tc = getattr(getattr(result, "solver", None), "termination_condition", None)
    if tc is not None and tc != TerminationCondition.optimal:
        raise RuntimeError(f"Solver did not find an optimum: {tc}")

    out = pd.DataFrame(
        {
            "Ein": [value(m.Ein[k]) for k in m.K],
            "Eout": [value(m.Eout[k]) for k in m.K],
            "soc_end": [value(m.S[k]) for k in m.K],
        }
    )
    out[["Ein", "Eout", "soc_end"]] = out[["Ein", "Eout", "soc_end"]].clip(lower=0)
    out.insert(0, "lbmp", prices)
    out.insert(3, "charge_state", np.r_[p.start_soc, out["soc_end"].to_numpy()[:-1]])
    if "hour" in df:
        out.insert(0, "hour", df["hour"].to_numpy())
    out["time_stamp"] = df["time_stamp"].to_numpy()
    out["revenue"] = out.Eout * out.lbmp / 1000
    out["charge_cost"] = out.Ein * out.lbmp / 1000
    out["degradation_cost"] = out.Eout * p.degradation_cost_per_kwh
    out["profit"] = out.revenue - out.charge_cost - out.degradation_cost
    return out


def optimize_year(
    df: pd.DataFrame,
    first_model_hour: int = 0,
    last_model_hour: Optional[int] = None,
    params: Optional[BatteryParams] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Optimise over rows first_model_hour..last_model_hour (inclusive, by the
    df's ``hour`` column; default: to the end). Extra keyword arguments go
    to :func:`optimize`.
    """
    hours = df["hour"]
    last = hours.max() if last_model_hour is None else last_model_hour
    window = df.loc[(hours >= first_model_hour) & (hours <= last)]
    return optimize(window, params=params, **kwargs)


def optimize_in_horizons(
    df: pd.DataFrame,
    horizon_hours: int = 24,
    params: Optional[BatteryParams] = None,
    terminal_soc: Union[str, float, None] = "initial",
    **kwargs,
) -> pd.DataFrame:
    """
    Optimise consecutive horizons of ``horizon_hours`` (at least 24), each
    starting from the state of energy the previous one ended with.

    Each horizon must end at or above ``terminal_soc`` ("initial" = the
    year's starting state), so the model cannot empty the battery at every
    boundary. The rolling discharge limit is applied inside each horizon;
    use daily_limit="calendar" with day-aligned horizons for a strict
    per-day limit across boundaries.
    """
    if horizon_hours < STEPS_PER_DAY:
        raise ValueError("horizon_hours must be at least 24")
    p = params or BatteryParams()
    target = p.start_soc if terminal_soc == "initial" else terminal_soc
    df = df.reset_index(drop=True)
    soc, parts = p.start_soc, []
    for start in range(0, len(df), horizon_hours):
        chunk = df.iloc[start : start + horizon_hours]
        chunk_params = replace(p, initial_soc_kwh=soc)
        res = optimize(chunk, chunk_params, terminal_soc=target, **kwargs)
        soc = float(res["soc_end"].iloc[-1])
        parts.append(res)
    return pd.concat(parts, ignore_index=True)


def summarize(results: pd.DataFrame) -> dict:
    """Annual totals required by the specification."""
    return {
        "total_revenue": results["revenue"].sum(),
        "total_charge_cost": results["charge_cost"].sum(),
        "total_degradation_cost": results["degradation_cost"].sum(),
        "total_profit": results["profit"].sum(),
        "total_discharged_kwh": results["Eout"].sum(),
    }
