import pytest

from ml.experiments.fruit_restriction.policies import (
    CLASS_NAMES, DEFAULT_MATRIX, Detection, FruitRestrictedPolicy, InvalidInputError,
    UnrestrictedPolicy, create_policy)

ID = {n: i for i, n in enumerate(CLASS_NAMES)}


def det(name, conf=0.9):
    return Detection(ID[name], conf, (0, 0, 10, 10))


ALL = [det(n) for n in CLASS_NAMES]


def names(dets):
    return {CLASS_NAMES[d.cls] for d in dets}


def test_unrestricted_returns_everything_unchanged():
    r = UnrestrictedPolicy().apply(ALL, "mango")
    assert list(r.kept) == ALL and r.removed == ()


def test_unrestricted_ignores_fruit_even_if_unknown():
    assert list(UnrestrictedPolicy().apply(ALL, None).kept) == ALL


@pytest.mark.parametrize("fruit,expected", [
    ("mango", {"Anthracnose", "Scab", "Fruit Rot", "Stem End Rot", "Healthy"}),
    ("banana", {"Anthracnose", "Fruit Rot", "Healthy"}),
    ("papaya", {"Anthracnose", "Black Spot", "Ring Spot", "Healthy"}),
])
def test_restricted_keeps_exactly_the_allowed_classes(fruit, expected):
    r = FruitRestrictedPolicy().apply(ALL, fruit)
    assert names(r.kept) == expected
    assert names(r.kept) | names(r.removed) == set(CLASS_NAMES)
    assert names(r.kept).isdisjoint(names(r.removed))


def test_black_spot_is_removed_on_mango_and_kept_on_papaya():
    d = [det("Black Spot")]
    assert FruitRestrictedPolicy().apply(d, "mango").kept == ()
    assert len(FruitRestrictedPolicy().apply(d, "papaya").kept) == 1


def test_order_and_values_of_kept_detections_are_preserved():
    dets = [det("Scab", 0.3), det("Anthracnose", 0.8), det("Ring Spot", 0.5)]
    kept = FruitRestrictedPolicy().apply(dets, "mango").kept
    assert [d.conf for d in kept] == [0.3, 0.8]


def test_input_is_not_modified():
    dets = list(ALL)
    FruitRestrictedPolicy().apply(dets, "papaya")
    assert dets == ALL


def test_empty_input_gives_empty_output():
    r = FruitRestrictedPolicy().apply([], "mango")
    assert r.kept == () and r.removed == ()


def test_unknown_fruit_is_rejected():
    with pytest.raises(InvalidInputError):
        FruitRestrictedPolicy().apply(ALL, "durian")


def test_unknown_class_id_is_rejected():
    with pytest.raises(InvalidInputError):
        FruitRestrictedPolicy().apply([Detection(99, 0.9, (0, 0, 1, 1))], "mango")
    with pytest.raises(InvalidInputError):
        FruitRestrictedPolicy().apply([Detection(-1, 0.9, (0, 0, 1, 1))], "mango")


def test_matrix_is_data_a_new_fruit_needs_no_code_change():
    matrix = dict(DEFAULT_MATRIX)
    matrix["guava"] = frozenset({ID["Anthracnose"], ID["Healthy"]})
    r = FruitRestrictedPolicy(matrix).apply(ALL, "guava")
    assert names(r.kept) == {"Anthracnose", "Healthy"}


def test_factory_builds_both_policies_and_rejects_unknown():
    assert isinstance(create_policy("unrestricted"), UnrestrictedPolicy)
    assert isinstance(create_policy("fruit_restricted"), FruitRestrictedPolicy)
    with pytest.raises(InvalidInputError):
        create_policy("nope")


def test_default_matrix_matches_thesis_table():
    assert DEFAULT_MATRIX["mango"] == frozenset(
        ID[n] for n in ("Anthracnose", "Scab", "Fruit Rot", "Stem End Rot", "Healthy"))
    assert DEFAULT_MATRIX["banana"] == frozenset(
        ID[n] for n in ("Anthracnose", "Fruit Rot", "Healthy"))
    assert DEFAULT_MATRIX["papaya"] == frozenset(
        ID[n] for n in ("Anthracnose", "Black Spot", "Ring Spot", "Healthy"))
