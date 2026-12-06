# Modeling battery dispatch behavior
[![Binder](https://mybinder.org/badge.svg)](https://mybinder.org/v2/gh/gschivley/battery_model/master)

This is a sample project modeling battery storage and dispatch behavior in the NYISO market. The goal is to understand how the example system might perform, the scale of expected profits, and how those profits might vary across the year.

Click on the "launch binder" button above to launch an interactive version of this repository and run code in a live environment.

## Organization
Functions to read data and run the optimization are included in the `src` folder. The optimization and exploration of results are included in the `Dispatch optimization` notebook. The `Price exploration` notebook includes a few figures exploring patterns in hourly LBMP values over the course of 2017. Tests are in `tests` (`python -m pytest`).

## Quick start
```bash
pip install -r requirements.txt   # HiGHS solver comes with highspy
python -m pytest
```
```python
from pathlib import Path
from src.read_data import read_all_lbmp
from src.battery_model import BatteryParams, optimize_year, summarize

df = read_all_lbmp(Path("2017_NYISO_LBMPs"), zone="N.Y.C.")
params = BatteryParams(max_charge_kw=100, max_discharge_kw=100,
                       energy_capacity_kwh=200, round_trip_efficiency=0.85,
                       max_daily_discharge_kwh=200, degradation_cost_per_kwh=0.0)
results = optimize_year(df, params=params)          # or daily_limit="calendar"
print(summarize(results))
```

### Efficiencies and time steps
- **Separate efficiencies.** `BatteryParams(charge_efficiency=0.95, discharge_efficiency=0.90)` sets grid-to-storage and storage-to-grid efficiency separately (round trip 85.5 %). Give both or neither: with neither, each is the square root of `round_trip_efficiency` (default 0.85). If all three are given, the round trip must equal the product.
- **Any step length.** Prices can be at any step that divides a day evenly, e.g. 15-minute day-ahead prices. The step is inferred from the median spacing of `time_stamp_utc` or `time_stamp`, or set with `optimize(..., step_hours=0.25)`. Power limits become `kW × step` per step, the rolling discharge window is 24 h of steps, and `optimize_in_horizons` counts `horizon_hours` in hours. `Ein`/`Eout` are kWh per step; `Pin`/`Pout` are the average kW in the step.

## Changes from the upstream model (gschivley/battery_model)
Fixes:
- Running a part of the year (`first_model_hour > 0`) crashed with `IndexError`, and output prices were looked up by position; both fixed.
- In the final hour the battery could deliver more energy than it held (`Eout <= S/sqrt(eta)` instead of `S*sqrt(eta)`). The state of energy now includes each hour's own flows, so the `0 <= S` bound covers this everywhere.
- The battery started at half capacity but could end empty, getting about 100 kWh for free. It must now end at least where it started (`terminal_soc`), and `initial_soc_kwh` lets horizons be chained (`optimize_in_horizons`).
- The rolling 24-hour discharge limit skipped the last windows; all full windows are now covered. `daily_limit="calendar"` applies it per calendar day instead.
- On the autumn daylight-saving day the two 01:00 hours could swap places; the file order is now kept and a `time_stamp_utc` column added.
- Charging and discharging in the same hour is blocked with a binary variable whenever a price is negative (otherwise the model could waste energy to earn negative prices).

Other changes: all battery inputs and the zone are parameters (`BatteryParams`, `zone=`), separate charge and discharge efficiencies, any time step that divides a day (with `Pin`/`Pout` power output in kW), an optional wear cost per kWh discharged, HiGHS as the default solver, the solver status is checked, current Pyomo and pandas 2 APIs, and the notebooks plot the most profitable week instead of a hard-coded week 52.

2017 N.Y.C. results with the assignment inputs:

| Run | Profit | Discharged | Full cycles |
|---|---|---|---|
| Upstream model | $1,471 | 68.8 MWh | 344 |
| Fixed model | $1,457 | 68.8 MWh | 344 |
| Calendar-day discharge limit | $1,478 | 69.3 MWh | 347 |
| Day-by-day horizons, state carried over | $1,284 | 71.3 MWh | 356 |
| Wear cost $0.02/kWh | $348 | 26.1 MWh | 130 |
| Wear cost $0.05/kWh | $80 | 3.7 MWh | 18 |
| Charge 95 % / discharge 90 % (round trip 85.5 %) | $1,441 | 67.8 MWh | 339 |
| Charge 90 % / discharge 95 % (round trip 85.5 %) | $1,502 | 70.3 MWh | 351 |

With the same round trip, the higher discharge efficiency earns more: capacity counts stored energy, so a full battery delivers 190 kWh to the grid instead of 180. The same year at 15-minute steps (each hourly price repeated four times) gives the same profit as the hourly model, in about 25 s instead of 3 s.

## Project specifications
The goal here is to analyze the revenue generation from a battery storage system that is performing energy arbitrage by participating in the NYISO day ahead energy market. What are the market dynamics? I'm not trying to build a system that will actually optimize battery storage behavior going into the future, just building a quick tool to see how things have worked in the past.

### System Requirements
1. The system SHALL optimize the battery storage dispatch (with an optimization time horizon of at
least 1 day) for the day ahead energy market
  - The battery storage’s State of Energy SHALL be continuous between optimization time
horizon boundaries
2. The system SHALL accept the following as inputs for the battery storage asset:
  - Max discharge power capacity (kW)
  - Max charge power capacity (kW)
  - Discharge energy capacity (kWh)
  - AC-AC Round-trip efficiency (%)
  - Maximum daily discharged throughput (kWh)
3. The system SHALL accept the following as inputs for the market revenues:
  - Hourly LBMP ($/MWh)
  - Zone
4. The system SHALL output the following values about a given battery storage system, for a year’s
worth of data, at an hourly resolution
  - Power output (kW)
  - State of Energy (kWh)
5. The system SHALL output the following summary values about a given storage system:
  - Total annual revenue generation ($)
  - Total annual charging cost ($)
  - Total annual discharged throughput (kWh)
6. The system SHALL output the following plots
  - A plot that includes both hourly battery dispatch and hourly LBMP for the most
profitable week
  - A plot that shows the total profit for each month

### Assignment
Using python, code a model that meets the Overall System Requirements and uses the following inputs and assumptions:
- Battery storage design inputs:
  - Max power capacity (both charge and discharge) = 100 kW
  - Discharge energy capacity = 200 kWh
  - AC-AC round trip efficiency = 85%
  - Maximum daily discharged throughput (kWh) = 200 kWh
- Market prices inputs
  - 2017 Hourly LBMPs
  - Zone = N.Y.C.
- Assumptions
  - The battery storage system has 100% depth of discharge capabilities
  - The battery storage system does not experience any degradation during the first
year of operation
  - The battery storage system is a price taker (i.e. receives the LBMP as the market
price)
  - The battery storage system charging cost and discharging revenue should both
be based on the wholesale LBMPs
  - The historical LBMP data can be used directly as a proxy for price forecasts (i.e.
no need to forecast future energy prices)
