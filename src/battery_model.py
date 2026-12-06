"""
Battery energy-arbitrage dispatch model (perfect price foresight).

Units
-----
Power in kW, energy in kWh, prices in $/MWh, money in $. The step length dt
is in hours: 1 for hourly prices, 0.25 for 15-minute prices.

Formulation (step k = 0 .. N-1)
-------------------------------
    S[k] = S[k-1] + eta_c * Ein[k] - Eout[k] / eta_d      (S[-1] = initial SOC)
    0 <= S[k] <= capacity
    0 <= Ein[k] <= max charge power * dt
    0 <= Eout[k] <= max discharge power * dt
    S[N-1] >= terminal SOC                                   (default: initial)
    discharge throughput limit per 24 h (rolling window or calendar day)
    optional binary: no simultaneous charge and discharge

Ein / Eout are energy per step at the grid connection (AC side); S is energy
stored. eta_c (grid to storage) and eta_d (storage to grid) default to
sqrt(round-trip efficiency) each.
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

HOURS_PER_DAY = 24
DEFAULT_ROUND_TRIP_EFFICIENCY = 0.85
DEFAULT_SOLVERS = ("appsi_highs", "highs", "glpk", "cbc")


@dataclass(frozen=True)
class BatteryParams:
    """Battery design inputs (defaults are the original assignment's)."""

    max_charge_kw: float = 100.0
    max_discharge_kw: float = 100.0
    energy_capacity_kwh: float = 200.0
    # AC-AC round-trip efficiency; None = 0.85, or the product of the two
    # efficiencies below when they are given.
    round_trip_efficiency: Optional[float] = None
    # Grid-to-storage and storage-to-grid efficiencies. Give both or
    # neither; neither = sqrt(round_trip_efficiency) each. After
    # construction all three fields hold the values the model uses.
    charge_efficiency: Optional[float] = None
    discharge_efficiency: Optional[float] = None
    # Max energy discharged in 24 h; None disables the limit.
    max_daily_discharge_kwh: Optional[float] = 200.0
    # State of energy at the start; None = half of capacity.
    initial_soc_kwh: Optional[float] = None
    # Wear cost charged per kWh discharged ($/kWh); 0 = no degradation cost.
    degradation_cost_per_kwh: float = 0.0

    def __post_init__(self):
        self._resolve_efficiencies()
        for name in ("max_charge_kw", "max_discharge_kw", "energy_capacity_kwh"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        soc = self.initial_soc_kwh
        if soc is not None and not 0 <= soc <= self.energy_capacity_kwh:
            raise ValueError("initial_soc_kwh must be within [0, capacity]")

    def _resolve_efficiencies(self):
        rt = self.round_trip_efficiency
        c, d = self.charge_efficiency, self.discharge_efficiency
        if (c is None) != (d is None):
            raise ValueError(
                "give both charge_efficiency and discharge_efficiency, or neither"
            )
        if c is None:
            rt = DEFAULT_ROUND_TRIP_EFFICIENCY if rt is None else rt
            _check_efficiency("round_trip_efficiency", rt)
            c = d = float(np.sqrt(rt))
        else:
            _check_efficiency("charge_efficiency", c)
            _check_efficiency("discharge_efficiency", d)
            if rt is None:
                rt = c * d
            elif abs(rt - c * d) > 1e-6:
                raise ValueError(
                    f"round_trip_efficiency {rt} does not equal "
                    f"charge_efficiency * discharge_efficiency = {c * d:.6g}"
                )
        # Frozen dataclass: store the resolved values so the three agree.
        object.__setattr__(self, "round_trip_efficiency", float(rt))
        object.__setattr__(self, "charge_efficiency", float(c))
        object.__setattr__(self, "discharge_efficiency", float(d))

    @property
    def start_soc(self) -> float:
        if self.initial_soc_kwh is None:
            return self.energy_capacity_kwh / 2
        return self.initial_soc_kwh


def _check_efficiency(name, eta):
    if not 0 < eta <= 1:
        raise ValueError(f"{name} must be in (0, 1]")


def infer_step_hours(df: pd.DataFrame) -> float:
    """
    Step length in hours from the median spacing of ``time_stamp_utc`` (if
    present) or ``time_stamp``. The median ignores the odd gap or repeat on
    daylight-saving days. Returns 1.0 for fewer than two rows.
    """
    col = "time_stamp_utc" if "time_stamp_utc" in df else "time_stamp"
    if len(df) < 2:
        return 1.0
    spacing = pd.to_datetime(df[col]).diff().dropna().median()
    hours = spacing / pd.Timedelta(hours=1)
    if not hours > 0:
        raise ValueError(
            f"cannot infer the step length: median spacing of {col} is {spacing}; "
            "pass step_hours"
        )
    return hours


def steps_per_day(step_hours: float) -> int:
    """Number of steps in 24 h; the step must divide a day evenly."""
    if not step_hours > 0:
        raise ValueError("step_hours must be positive")
    steps = HOURS_PER_DAY / step_hours
    if abs(steps - round(steps)) > 1e-6:
        raise ValueError(f"step_hours={step_hours} does not divide 24 h into whole steps")
    return int(round(steps))


def _resolve_step(df: pd.DataFrame, step_hours: Optional[float]) -> float:
    dt = infer_step_hours(df) if step_hours is None else float(step_hours)
    steps_per_day(dt)  # validates
    return dt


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
    step_hours: Optional[float] = None,
) -> pd.DataFrame:
    """
    Optimise battery charge/discharge against prices at a fixed time step.

    Parameters
    ----------
    df : DataFrame
        Rows in time order, one per step, with columns ``lbmp`` ($/MWh) and
        ``time_stamp``; an ``hour`` column is carried through if present.
    params : BatteryParams, optional
        Battery inputs; defaults to the original assignment.
    daily_limit : {"rolling", "calendar"}
        "rolling": every 24 consecutive hours; "calendar": each calendar day.
    terminal_soc : "initial", float or None
        Minimum state of energy at the end: "initial" (default) returns the
        battery to where it started, a number sets kWh, None leaves it free.
    prevent_simultaneous : bool, optional
        Forbid charging and discharging in the same step (adds binaries).
        None (default) turns it on only when a price is negative, the only
        case where doing both at once can pay.
    solver : str, optional
        Pyomo solver name; default is the first of DEFAULT_SOLVERS available.
    step_hours : float, optional
        Length of one step in hours (1 = hourly, 0.25 = 15 minutes); must
        divide 24 h evenly. Default: inferred with :func:`infer_step_hours`
        (give it explicitly for a single-row df).

    Returns
    -------
    DataFrame
        Per step: Ein, Eout (kWh in the step), charge_state (kWh at the
        start of the step), soc_end (kWh at the end), Pin, Pout (average kW
        in the step), lbmp, revenue, charge_cost, degradation_cost and
        profit ($).
    """
    p = params or BatteryParams()
    if daily_limit not in ("rolling", "calendar"):
        raise ValueError("daily_limit must be 'rolling' or 'calendar'")
    df = df.reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise ValueError("df is empty")
    prices = df["lbmp"].to_numpy(dtype=float)
    dt = _resolve_step(df, step_hours)
    window_steps = steps_per_day(dt)
    max_in = p.max_charge_kw * dt  # kWh per step
    max_out = p.max_discharge_kw * dt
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

    eta_c, eta_d = p.charge_efficiency, p.discharge_efficiency

    m = ConcreteModel()
    m.K = RangeSet(0, n - 1)
    m.price = Param(m.K, initialize=dict(enumerate(prices / 1000.0)))  # $/kWh
    m.Ein = Var(m.K, bounds=(0, max_in))
    m.Eout = Var(m.K, bounds=(0, max_out))
    m.S = Var(m.K, bounds=(0, p.energy_capacity_kwh))

    def balance(m, k):
        prev = p.start_soc if k == 0 else m.S[k - 1]
        return m.S[k] == prev + eta_c * m.Ein[k] - m.Eout[k] / eta_d

    m.balance = Constraint(m.K, rule=balance)
    m.terminal = Constraint(expr=m.S[n - 1] >= end_soc)

    if p.max_daily_discharge_kwh is not None:
        dmax = p.max_daily_discharge_kwh
        if daily_limit == "rolling":
            # Every full 24 h window; with fewer steps, the whole horizon.
            # (Direct sums solve faster in HiGHS than a cumulative-discharge
            # variable, even at 15-minute steps.)
            starts = range(0, max(n - window_steps, 0) + 1)
            windows = [range(s, min(s + window_steps, n)) for s in starts]
        else:
            days = pd.to_datetime(df["time_stamp"]).dt.normalize()
            windows = [list(idx) for idx in df.groupby(days).indices.values()]
        m.W = RangeSet(0, len(windows) - 1)
        m.daily = Constraint(
            m.W, rule=lambda m, w: sum(m.Eout[k] for k in windows[w]) <= dmax
        )

    if prevent_simultaneous:
        m.charging = Var(m.K, domain=Binary)
        m.no_sim_in = Constraint(
            m.K, rule=lambda m, k: m.Ein[k] <= max_in * m.charging[k]
        )
        m.no_sim_out = Constraint(
            m.K,
            rule=lambda m, k: m.Eout[k] <= max_out * (1 - m.charging[k]),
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
    out["Pin"] = out.Ein / dt
    out["Pout"] = out.Eout / dt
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
    step_hours: Optional[float] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Optimise consecutive horizons of ``horizon_hours`` (at least 24, a whole
    number of steps), each starting from the state of energy the previous
    one ended with. ``step_hours`` is inferred from the whole df if omitted.

    Each horizon must end at or above ``terminal_soc`` ("initial" = the
    year's starting state), so the model cannot empty the battery at every
    boundary. The rolling discharge limit is applied inside each horizon;
    use daily_limit="calendar" with day-aligned horizons for a strict
    per-day limit across boundaries.
    """
    if horizon_hours < HOURS_PER_DAY:
        raise ValueError("horizon_hours must be at least 24")
    p = params or BatteryParams()
    target = p.start_soc if terminal_soc == "initial" else terminal_soc
    df = df.reset_index(drop=True)
    dt = _resolve_step(df, step_hours)
    horizon_steps = horizon_hours / dt
    if abs(horizon_steps - round(horizon_steps)) > 1e-6:
        raise ValueError("horizon_hours must be a whole number of steps")
    horizon_steps = int(round(horizon_steps))
    soc, parts = p.start_soc, []
    for start in range(0, len(df), horizon_steps):
        chunk = df.iloc[start : start + horizon_steps]
        chunk_params = replace(p, initial_soc_kwh=soc)
        res = optimize(
            chunk, chunk_params, terminal_soc=target, step_hours=dt, **kwargs
        )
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
