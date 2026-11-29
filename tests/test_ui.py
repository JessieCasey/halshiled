"""The side-by-side UI renders in simulated mode (no API) and in saved-results mode."""

from __future__ import annotations

from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
UI = str(Path(__file__).parents[1] / "test_workflow" / "ui.py")


def test_ui_runs_both_workflows_in_simulated_mode(tmp_path, monkeypatch):
    import paths

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paths, "THESIS", tmp_path / "results" / "thesis")  # no results file: the panel shows its hint
    app = testing.AppTest.from_file(UI, default_timeout=120).run()
    app.sidebar.radio[0].set_value("Симуляція (без API)").run()
    app.sidebar.button[0].click().run()
    assert not app.exception
    labels = [expander.label for expander in app.expander]
    assert labels.count("✍️ Агент-автор відповіді") == 1  # left column: unprotected
    assert any(label.startswith("✍️ Агент-автор відповіді —") for label in labels)  # right column: guarded
    assert len(app.metric) >= 6


def test_ui_replays_saved_results(tmp_path, monkeypatch):
    import run_experiments

    import paths

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paths, "THESIS", tmp_path / "results" / "thesis")
    assert run_experiments.main(["--dry-run", "--only", "C1", "--limit", "2", "--out", str(paths.THESIS)]) == 0
    app = testing.AppTest.from_file(UI, default_timeout=120).run()
    assert not app.exception
    assert any(metric.label == "без бібліотеки" for metric in app.metric)
