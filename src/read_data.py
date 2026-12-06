from pathlib import Path

import pandas as pd

NYISO_TZ = "America/New_York"


def read_filter_lbmp(path, zone="N.Y.C."):
    """
    Read one NYISO day-ahead zonal LBMP csv file and keep one zone.

    Parameters
    ----------
    path : str or Path
        Path to csv file with LBMP data
    zone : str
        NYISO zone name, e.g. "N.Y.C.", "CAPITL", "WEST"

    Returns
    -------
    DataFrame
        df with 3 columns (time_stamp, name, lbmp), in file order
    """
    df = pd.read_csv(path, parse_dates=["Time Stamp"], date_format="%m/%d/%Y %H:%M")
    df = df.loc[df.Name == zone, ["Time Stamp", "Name", "LBMP ($/MWHr)"]]
    df.columns = ["time_stamp", "name", "lbmp"]
    return df


def read_all_lbmp(data_path, zone="N.Y.C."):
    """
    Read and combine all daily LBMP files under ``data_path`` for one zone.

    Rows keep their order within each file, so the two 01:00 hours on the
    autumn daylight-saving day stay in the right order. A UTC timestamp
    column is added so every hour is unique.

    Returns
    -------
    DataFrame
        columns: time_stamp (local, naive), name, lbmp ($/MWh),
        time_stamp_utc, hour (0-based position in the year)
    """
    fnames = sorted(Path(data_path).glob("**/*.csv"))
    if not fnames:
        raise FileNotFoundError(f"No csv files under {data_path}")
    df = pd.concat([read_filter_lbmp(f, zone) for f in fnames], ignore_index=True)
    if df.empty:
        raise ValueError(f"No rows for zone {zone!r}")
    df = df.sort_values("time_stamp", kind="stable").reset_index(drop=True)
    df["time_stamp_utc"] = (
        df["time_stamp"].dt.tz_localize(NYISO_TZ, ambiguous="infer").dt.tz_convert("UTC")
    )
    df["hour"] = df.index
    return df


def read_all_nyc(data_path):
    """Backward-compatible wrapper: all files, N.Y.C. zone."""
    return read_all_lbmp(data_path, zone="N.Y.C.")
