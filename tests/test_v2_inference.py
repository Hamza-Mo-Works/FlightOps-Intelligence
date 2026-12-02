"""Check categorical encoding and probability guards in the real V2 predictor."""
import pytest
from _flightops_support import v2_case


def test_training_categories_are_restored(weather):
    args, captured, manifest = v2_case(weather)
    weather["predict_delay_v2"](*args)
    for column in weather["CATEGORICAL"]:
        assert list(captured["frame"][column].cat.categories) == manifest["category_levels"][column]


def test_unseen_category_is_rejected(weather):
    args, _, manifest = v2_case(weather)
    manifest["category_levels"]["airline"] = ["DL"]
    with pytest.raises(weather["PredictionUnavailable"], match="categories"):
        weather["predict_delay_v2"](*args)


@pytest.mark.parametrize("probability", [float("nan"), -.1, 1.1])
def test_invalid_probabilities_are_rejected(weather, probability):
    args, _, _ = v2_case(weather, probability=probability)
    with pytest.raises(RuntimeError, match="probability"):
        weather["predict_delay_v2"](*args)
