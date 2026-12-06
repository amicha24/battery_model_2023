from pathlib import Path

import pytest

from src.read_data import read_all_lbmp, read_all_nyc

DATA = Path(__file__).resolve().parents[1] / "2017_NYISO_LBMPs"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="2017 data not present")


def test_full_year_hours():
    df = read_all_nyc(DATA)
    assert len(df) == 8760
    assert df.time_stamp_utc.is_unique
    assert df.time_stamp_utc.is_monotonic_increasing
    assert df.hour.tolist() == list(range(8760))


def test_autumn_dst_hours_keep_file_order():
    df = read_all_nyc(DATA)
    repeated = df.loc[df.time_stamp == "2017-11-05 01:00", "lbmp"].tolist()
    assert repeated == [19.38, 20.87]  # order in 20171105damlbmp_zone.csv


def test_other_zone():
    df = read_all_lbmp(DATA, zone="CAPITL")
    assert len(df) == 8760
    assert (df.name == "CAPITL").all()


def test_unknown_zone_raises():
    with pytest.raises(ValueError):
        read_all_lbmp(DATA, zone="NOPE")


def test_nyiso_step_is_one_hour():
    from src.battery_model import infer_step_hours

    assert infer_step_hours(read_all_nyc(DATA)) == 1.0
