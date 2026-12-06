import numpy as np
import pandas as pd
import pytest

from src.battery_model import (
    BatteryParams,
    optimize,
    optimize_in_horizons,
    optimize_year,
    summarize,
)

TOL = 1e-6


def prices_df(prices, start="2017-01-01"):
    n = len(prices)
    return pd.DataFrame(
        {
            "time_stamp": pd.date_range(start, periods=n, freq="h"),
            "lbmp": np.asarray(prices, dtype=float),
            "hour": np.arange(n),
        }
    )


def daily_pattern(days=3, low=20.0, high=80.0):
    """Cheap nights, expensive evenings."""
    day = [low] * 6 + [40.0] * 11 + [high] * 4 + [40.0] * 3
    return prices_df(day * days)


def check_energy_balance(res, p):
    eta = np.sqrt(p.round_trip_efficiency)
    expected = res.charge_state + eta * res.Ein - res.Eout / eta
    assert np.allclose(res.soc_end, expected, atol=1e-5)


def test_energy_balance_and_bounds():
    p = BatteryParams()
    res = optimize(daily_pattern(), p)
    check_energy_balance(res, p)
    assert res.Ein.max() <= p.max_charge_kw + TOL
    assert res.Eout.max() <= p.max_discharge_kw + TOL
    assert res.soc_end.max() <= p.energy_capacity_kwh + TOL
    assert res.soc_end.min() >= -TOL


def test_returns_to_initial_soc_by_default():
    p = BatteryParams()
    res = optimize(daily_pattern(), p)
    assert res.soc_end.iloc[-1] >= p.start_soc - TOL


def test_free_terminal_soc_empties_battery():
    res = optimize(daily_pattern(), terminal_soc=None)
    assert res.soc_end.iloc[-1] == pytest.approx(0, abs=1e-5)


def test_last_hour_cannot_discharge_more_than_stored():
    # High price only in the final hour: old model let Eout = S / sqrt(eta).
    p = BatteryParams(initial_soc_kwh=50, max_daily_discharge_kwh=None)
    res = optimize(prices_df([10, 10, 500]), p, terminal_soc=None)
    eta = np.sqrt(p.round_trip_efficiency)
    stored_before_last = res.charge_state.iloc[-1] + eta * res.Ein.iloc[-1]
    assert res.Eout.iloc[-1] <= stored_before_last * eta + TOL
    check_energy_balance(res, p)


def test_partial_window_runs_with_correct_prices():
    df = daily_pattern(days=14)
    res = optimize_year(df, first_model_hour=168, last_model_hour=335)
    assert len(res) == 168
    assert res.hour.tolist() == list(range(168, 336))
    assert np.allclose(res.lbmp, df.lbmp.iloc[168:336])


@pytest.mark.parametrize("mode", ["rolling", "calendar"])
def test_daily_discharge_limit(mode):
    p = BatteryParams(max_daily_discharge_kwh=150)
    df = daily_pattern(days=4)
    res = optimize(df, p, daily_limit=mode)
    if mode == "rolling":
        windows = res.Eout.rolling(24).sum().dropna()
    else:
        windows = res.groupby(res.time_stamp.dt.date).Eout.sum()
    assert windows.max() <= 150 + 1e-5
    # The final 24 hours are also covered (old model skipped them).
    assert res.Eout.iloc[-24:].sum() <= 150 + 1e-5


def test_no_simultaneous_charge_discharge_with_negative_prices():
    df = prices_df([-50, -50, -50, -50, 30, 30, 30, 30] * 3)
    res = optimize(df)  # auto-enabled because prices are negative
    both = (res.Ein > 1e-6) & (res.Eout > 1e-6)
    assert not both.any()


def test_parameters_are_respected():
    p = BatteryParams(
        max_charge_kw=25,
        max_discharge_kw=40,
        energy_capacity_kwh=60,
        round_trip_efficiency=0.9,
        max_daily_discharge_kwh=None,
    )
    res = optimize(daily_pattern(), p)
    assert res.Ein.max() <= 25 + TOL
    assert res.Eout.max() <= 40 + TOL
    assert res.soc_end.max() <= 60 + TOL
    check_energy_balance(res, p)


def test_degradation_cost_reduces_cycling():
    df = daily_pattern(days=3, low=40, high=50)  # thin spread
    cheap = summarize(optimize(df))
    costly = summarize(optimize(df, BatteryParams(degradation_cost_per_kwh=0.05)))
    assert costly["total_discharged_kwh"] < cheap["total_discharged_kwh"]


def test_flat_prices_give_no_trading():
    res = optimize(prices_df([40.0] * 48))
    assert res.Eout.sum() == pytest.approx(0, abs=1e-5)
    assert res.profit.sum() == pytest.approx(0, abs=1e-6)


def test_horizons_carry_state_of_energy():
    p = BatteryParams()
    res = optimize_in_horizons(daily_pattern(days=3), horizon_hours=24, params=p)
    assert len(res) == 72
    # Each horizon starts where the previous one ended.
    assert np.allclose(res.charge_state.iloc[1:], res.soc_end.iloc[:-1], atol=1e-5)
    check_energy_balance(res, p)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        BatteryParams(round_trip_efficiency=1.2)
    with pytest.raises(ValueError):
        BatteryParams(initial_soc_kwh=500)
    with pytest.raises(ValueError):
        optimize(daily_pattern(), daily_limit="weekly")
    with pytest.raises(ValueError):
        optimize_in_horizons(daily_pattern(), horizon_hours=12)
