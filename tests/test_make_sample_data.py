from pathlib import Path
import subprocess
import sys

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_sample_data.py"


def test_sample_generator_writes_48_hourly_utc_observations(tmp_path):
    subprocess.run(
        [sys.executable, "-W", "error:'H' is deprecated:FutureWarning", str(SCRIPT)],
        cwd=tmp_path,
        check=True,
    )

    sample = pd.read_csv(tmp_path / "data/sample/sample_ndbc_socal.csv")
    times = pd.to_datetime(sample["time_utc"])
    expected_times = pd.Series(
        pd.date_range(times.iloc[0], periods=48, freq="h", tz="UTC"),
        name="time_utc",
    )
    pd.testing.assert_series_equal(times, expected_times)
