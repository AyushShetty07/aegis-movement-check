"""Headless smoke tests for the Streamlit app.

These do not need a video: they check that the landing page renders and that
the synthetic demo drives the full results view without exceptions.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_landing_page_renders():
    app = AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    body = " ".join(str(item.value) for item in app.markdown)
    assert "Prototype for demonstration only" in body


def test_demo_mode_renders_full_results():
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.checkbox(key="demo_mode").check().run()

    assert not app.exception
    labels = [metric.label for metric in app.metric]
    assert labels[:4] == [
        "Repetitions",
        "Squat depth",
        "Tempo",
        "L/R asymmetry",
    ]
    assert app.metric[0].value == "5"

    # Four traffic-light flags are rendered as markdown cards.
    body = " ".join(str(item.value) for item in app.markdown)
    assert "Squat depth" in body
    assert "Fatigue pattern" in body
