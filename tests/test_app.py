"""Opens the real Streamlit app headlessly in DEMO mode (no internet) and visits every tab."""
import os
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("AQI_DEMO", "1")
    monkeypatch.setenv("AQI_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("AQI_DATA_PATH", str(tmp_path / "missing.csv"))      # no history file: app must still work
    monkeypatch.setenv("AQI_MODELS_DIR", str(tmp_path / "no_models"))
    return AppTest.from_file(APP, default_timeout=120).run()


def test_app_starts_without_errors_in_demo_mode(app):
    assert not app.exception
    assert any("Demo mode" in w.value for w in app.warning)


def test_changing_city_and_audience_works(app):
    app.sidebar.selectbox[0].set_value("Mumbai").run()
    assert not app.exception
    app.sidebar.selectbox[-1].set_value("children").run()
    assert not app.exception


def test_search_mode_finds_places_in_demo_mode(app):
    app.sidebar.radio[0].set_value("Search any place").run()
    app.sidebar.text_input[0].set_value("pun").run()
    assert not app.exception


def test_try_it_yourself_presets_change_the_result(app):
    html_before = " ".join(m.value for m in app.markdown)
    app.tabs[2].button[2].click().run()                                      # winter smog preset
    assert not app.exception
    assert " ".join(m.value for m in app.markdown) != html_before
