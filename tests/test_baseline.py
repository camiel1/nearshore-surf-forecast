from math import isfinite
from pathlib import Path

import pandas as pd
import pytest

from src.models.baseline import make_baseline_forecast


SAMPLE = Path(__file__).resolve().parents[1] / "data/sample/sample_ndbc_socal.csv"


@pytest.mark.filterwarnings("error:.*'H' is deprecated:FutureWarning")
def test_sample_baseline_preserves_history_and_projects_a_flat_hourly_horizon():
    observations = pd.read_csv(SAMPLE)
    observations["time_utc"] = pd.to_datetime(observations["time_utc"], utc=True)

    forecast = make_baseline_forecast(observations)

    flags = forecast["is_forecast"]
    assert pd.api.types.is_bool_dtype(flags)
    assert flags.tolist() == [False] * len(observations) + [True] * 6
    assert str(forecast["time_utc"].dt.tz) == "UTC"

    history = forecast.loc[~flags]
    assert history["time_utc"].tolist() == observations["time_utc"].tolist()

    future = forecast.loc[flags]
    last_observation = observations["time_utc"].max()
    assert future["time_utc"].tolist() == [
        last_observation + pd.Timedelta(hours=lead_hours)
        for lead_hours in range(1, 7)
    ]
    values = future["surf_face_proxy_ft"]
    assert all(isfinite(value) for value in values)
    assert values.nunique() == 1
