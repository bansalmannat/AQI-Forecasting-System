import pytest

from src.advice import GROUPS, SENSITIVE, effective_level, get_advice
from src.aqi import CATEGORIES


@pytest.mark.parametrize("level", range(6))
@pytest.mark.parametrize("group", list(GROUPS))
def test_every_category_and_group_has_complete_advice(level, group):
    a = get_advice(level, group)
    assert a["category"] == CATEGORIES[level]
    assert len(a["cards"]) == 5 and all(txt for _, _, txt in a["cards"])
    assert a["go_out"] and a["meaning"]


def test_sensitive_groups_get_the_next_worse_advice_but_never_beyond_severe():
    for g in SENSITIVE:
        assert effective_level(2, g) == 3 and effective_level(5, g) == 5
    assert effective_level(2, "general") == 2
    assert get_advice(2, "children")["adjusted"] and not get_advice(2, "general")["adjusted"]


def test_bad_air_always_includes_a_get_help_note():
    assert any("medical help" in n for n in get_advice(4, "general")["notes"])
    assert not any("medical help" in n for n in get_advice(0, "general")["notes"])


def test_severe_air_says_to_stay_in():
    assert "indoors" in get_advice(5, "general")["go_out"].lower()
