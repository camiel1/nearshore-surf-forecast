from pathlib import Path

import pandas as pd

from src.ingest.ndbc_pull import parse_ndbc_realtime


FIXTURES = Path(__file__).parent / "fixtures"


def test_standard_header_skips_units_and_preserves_missing_measurements():
    text = (FIXTURES / "ndbc_standard.txt").read_text(encoding="utf-8")
    observations = parse_ndbc_realtime(text)

    assert observations["time_utc"].tolist() == [
        pd.Timestamp("2025-08-24 23:50", tz="UTC"),
        pd.Timestamp("2025-08-25 00:00", tz="UTC"),
    ]
    assert str(observations["time_utc"].dt.tz) == "UTC"
    assert observations["WVHT"].tolist() == [1.25, 1.50]
    assert observations.loc[0, "WSPD"] == 5.0
    assert pd.isna(observations.loc[0, "DPD"])
    assert pd.isna(observations.loc[1, "WSPD"])
    assert observations.loc[1, "DPD"] == 11.0


def test_short_year_without_minutes_defaults_to_start_of_hour():
    text = (FIXTURES / "ndbc_short_year_no_minutes.txt").read_text(encoding="utf-8")
    observations = parse_ndbc_realtime(text)

    assert observations["time_utc"].tolist() == [
        pd.Timestamp("2025-08-24 21:00", tz="UTC")
    ]
    assert observations["WVHT"].tolist() == [1.0]
