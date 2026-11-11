"""Headless smoke test of the Streamlit interface."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_runs_stage1_search():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Stage 1: explicit index oracle")
    at.sidebar.slider[0].set_value(3)
    at.run()
    at.sidebar.button[0].click()
    at.run()
    assert not at.exception, at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Found by quantum search"] == "3"
    assert values["Oracle verified"] == "PASS"
