import numpy as np
import pandas as pd
import pytest

from src.battery_model import (
    BatteryParams,
    infer_step_hours,
    optimize,
    optimize_in_horizons,
    optimize_year,
    steps_per_day,
    summarize,
)

TOL = 1e-6


def prices_df(prices, start="2017-01-01", freq="h"):
    n = len(prices)
    return pd.DataFrame(
        {
            "time_stamp": pd.date_range(start, periods=n, freq=freq),
            "lbmp": np.asarray(prices, dtype=float),
            "hour": np.arange(n),
        }
    )


def daily_pattern(days=3, low=20.0, high=80.0):
    """Cheap nights, expensive evenings."""
    day = [low] * 6 + [40.0] * 11 + [high] * 4 + [40.0] * 3
    return prices_df(day * days)


def quarter_hourly(hourly):
    """15-minute version of an hourly df: each price repeated 4 times."""
    return prices_df(np.repeat(hourly.lbmp.to_numpy(), 4), freq="15min")


def check_energy_balance(res, p):
    eta_c, eta_d = p.charge_efficiency, p.discharge_efficiency
    expected = res.charge_state + eta_c * res.Ein - res.Eout / eta_d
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


# --- separate charge and discharge efficiencies


def test_default_efficiency_is_split_evenly():
    p = BatteryParams()
    assert p.round_trip_efficiency == pytest.approx(0.85)
    assert p.charge_efficiency == pytest.approx(np.sqrt(0.85))
    assert p.discharge_efficiency == pytest.approx(np.sqrt(0.85))
    q = BatteryParams(round_trip_efficiency=0.81)
    assert q.charge_efficiency == pytest.approx(0.9)


def test_separate_efficiencies_enter_the_balance():
    p = BatteryParams(charge_efficiency=0.95, discharge_efficiency=0.90)
    assert p.round_trip_efficiency == pytest.approx(0.855)
    res = optimize(daily_pattern(), p)
    assert res.Ein.sum() > 1  # it trades
    check_energy_balance(res, p)  # fails if the two were swapped


def test_round_trip_holds_with_separate_efficiencies():
    # Start and end empty: delivered energy = round trip * energy bought.
    p = BatteryParams(
        charge_efficiency=0.98, discharge_efficiency=0.88, initial_soc_kwh=0
    )
    res = optimize(daily_pattern(), p, terminal_soc=None)
    assert res.soc_end.iloc[-1] == pytest.approx(0, abs=1e-5)
    assert res.Eout.sum() == pytest.approx(0.98 * 0.88 * res.Ein.sum(), rel=1e-6)


def test_efficiency_inputs_are_validated():
    with pytest.raises(ValueError):
        BatteryParams(charge_efficiency=0.95)  # needs both
    with pytest.raises(ValueError):
        BatteryParams(
            round_trip_efficiency=0.85, charge_efficiency=0.95, discharge_efficiency=0.9
        )  # 0.95 * 0.9 = 0.855
    with pytest.raises(ValueError):
        BatteryParams(charge_efficiency=1.05, discharge_efficiency=0.8)
    p = BatteryParams(
        round_trip_efficiency=0.855, charge_efficiency=0.95, discharge_efficiency=0.9
    )
    assert p.round_trip_efficiency == 0.855


def test_horizons_keep_separate_efficiencies():
    p = BatteryParams(charge_efficiency=0.97, discharge_efficiency=0.89)
    res = optimize_in_horizons(daily_pattern(days=2), params=p)
    check_energy_balance(res, p)


# --- sub-hourly time steps


def test_step_length_is_inferred():
    assert infer_step_hours(daily_pattern()) == 1.0
    assert infer_step_hours(quarter_hourly(daily_pattern())) == 0.25
    # A repeated hour (autumn DST in local time) does not change the median.
    df = daily_pattern()
    df.loc[2, "time_stamp"] = df.loc[1, "time_stamp"]
    assert infer_step_hours(df) == 1.0


def test_step_length_is_validated():
    assert steps_per_day(0.25) == 96
    with pytest.raises(ValueError):
        steps_per_day(0.7)  # 24 / 0.7 is not whole
    with pytest.raises(ValueError):
        steps_per_day(0)
    same_time = prices_df([20.0, 30.0, 40.0])
    same_time["time_stamp"] = same_time.time_stamp.iloc[0]
    with pytest.raises(ValueError, match="step_hours"):
        optimize(same_time)


def test_quarter_hour_limits_and_power():
    p = BatteryParams(max_charge_kw=100, max_discharge_kw=80)
    res = optimize(quarter_hourly(daily_pattern()), p)
    assert res.Ein.max() <= 25 + TOL  # 100 kW for 15 minutes
    assert res.Eout.max() <= 20 + TOL
    assert res.Pin.max() == pytest.approx(100)
    assert np.allclose(res.Pout, res.Eout * 4)
    # The rolling 24 h window is 96 steps long, last window included.
    assert res.Eout.rolling(96).sum().max() <= p.max_daily_discharge_kwh + 1e-5
    check_energy_balance(res, p)


@pytest.mark.parametrize("mode", ["rolling", "calendar"])
def test_quarter_hours_match_hourly_when_prices_are_flat_within_hours(mode):
    # Same prices, finer steps: the optimum cannot change.
    hourly = daily_pattern(days=3)
    coarse = summarize(optimize(hourly, daily_limit=mode))
    fine = summarize(optimize(quarter_hourly(hourly), daily_limit=mode))
    assert fine["total_profit"] == pytest.approx(coarse["total_profit"], rel=1e-6)


def test_explicit_step_overrides_time_stamps():
    res = optimize(daily_pattern(), step_hours=0.5)
    assert res.Ein.max() <= 50 + TOL
    assert np.allclose(res.Pin, res.Ein * 2)


def test_horizons_with_quarter_hours():
    df = quarter_hourly(daily_pattern(days=3))
    res = optimize_in_horizons(df, horizon_hours=24)
    assert len(res) == 288
    assert np.allclose(res.charge_state.iloc[1:], res.soc_end.iloc[:-1], atol=1e-5)
    with pytest.raises(ValueError):
        optimize_in_horizons(df, horizon_hours=24.1)
