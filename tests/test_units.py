import pandas as pd
import pytest

from src.features.build import add_units


def test_wave_height_and_wind_units_preserve_missing_values():
    observations = pd.DataFrame({"WVHT": [2.0, None], "WSPD": [5.0, None]})
    converted = add_units(observations)

    assert converted.loc[0, "Hs_m"] == 2.0
    assert converted.loc[0, "Hs_ft"] == pytest.approx(6.56168)
    assert converted.loc[0, "wind_ms"] == 5.0
    assert converted.loc[0, "wind_mph"] == pytest.approx(11.1847)
    assert converted.loc[0, "wind_kt"] == pytest.approx(9.7192)
    unit_columns = ["Hs_m", "Hs_ft", "wind_ms", "wind_mph", "wind_kt"]
    assert converted.loc[1, unit_columns].isna().all()
