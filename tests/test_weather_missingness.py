"""Check model inputs with missing origin and destination weather snapshots."""
from datetime import datetime, timezone, timedelta
import pytest
from _flightops_support import v2_case


@pytest.mark.parametrize("stations", [[], ["JFK"], ["JFK", "LAX"]])
def test_zero_one_or_two_weather_snapshots(weather, stations):
    cutoff = datetime(2025, 11, 5, 14, tzinfo=timezone.utc)
    observations = {station: {"station": station, "observation_utc": (cutoff - timedelta(minutes=30)).isoformat(), "tmpf": 50}
                    for station in stations}
    args, captured, _ = v2_case(weather, observations)
    result = weather["predict_delay_v2"](*args)
    frame = captured["frame"]
    assert list(frame.columns) == list(weather["FEATURES"])
    for prefix, station in [("origin", "JFK"), ("dest", "LAX")]:
        assert frame.iloc[0][f"{prefix}_wx_available"] == float(station in stations)
        assert result["weather"][prefix]["available"] is (station in stations)
        if station not in stations:
            assert frame[f"{prefix}_wx_tmpf"].isna().all()
    assert result["probability"] == .3 and result["alert"] is True


@pytest.mark.parametrize("age", [14, 212])
def test_weather_outside_age_window_is_rejected(weather, age):
    cutoff = datetime(2025, 11, 5, 14, tzinfo=timezone.utc)
    args, _, _ = v2_case(weather, {"JFK": {"station": "JFK", "observation_utc": (cutoff - timedelta(minutes=age)).isoformat()}})
    with pytest.raises(RuntimeError, match="cutoff"):
        weather["predict_delay_v2"](*args)
