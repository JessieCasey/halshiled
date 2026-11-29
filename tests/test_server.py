"""The web UI's API server, offline: demo mode (simulated LLM) and a dry-run results file."""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("fastapi")
import server
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    import run_experiments

    folder = tmp_path_factory.mktemp("results")
    out = folder / "thesis"
    assert run_experiments.main(["--dry-run", "--only", "C1,C2", "--limit", "3", "--out", str(out)]) == 0
    return out


@pytest.fixture
def client(results, monkeypatch):
    monkeypatch.setenv("HALSHIELD_RESULTS_DIR", str(results))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return TestClient(server.app)


@pytest.fixture
def empty_client(tmp_path, monkeypatch):
    monkeypatch.setenv("HALSHIELD_RESULTS_DIR", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return TestClient(server.app)


def events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_meta_lists_modes_protections_and_results(client):
    meta = client.get("/api/meta").json()
    modes = {mode["id"]: mode["available"] for mode in meta["modes"]}
    assert modes == {"saved": True, "demo": True, "live": False}
    protections = {p["id"]: p for p in meta["protections"]}
    assert protections["opt+guardian"]["saved"] and protections["opt+guardian+critic"]["saved"]
    assert not protections["all-rewrite"]["saved"]
    assert meta["results"] == {"C1": True, "C2": True, "C3": False}
    assert len(meta["saved_cases"]) == 3


def test_live_mode_is_offered_when_a_key_is_set(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    modes = {mode["id"]: mode["available"] for mode in client.get("/api/meta").json()["modes"]}
    assert modes["live"]


def test_questions_are_the_bench_cases(client):
    questions = client.get("/api/questions").json()
    assert len(questions) == 92
    first = questions[0]
    assert set(first) >= {"id", "category", "category_label", "question", "gold", "traps", "answerable"}
    assert first["category_label"] != first["category"]  # Ukrainian label


def test_ask_streams_both_apps_step_by_step_and_grades_them(client):
    response = client.post(
        "/api/ask", json={"question": "How long does a K3 fly?", "case_id": "c01", "mode": "demo", "protection": "all"}
    )
    assert response.status_code == 200
    stream = events(response)
    assert stream[0]["type"] == "start" and stream[-1]["type"] == "done"
    for side in ("plain", "guarded"):
        steps = [e["agent"] for e in stream if e["type"] == "step" and e["side"] == side]
        assert steps == ["retrieve", "researcher", "analyst", "writer"]
        (result,) = [e["result"] for e in stream if e["type"] == "result" and e["side"] == side]
        assert {"answer", "hallucinated", "correct", "missing_facts", "tokens", "calls", "cost_usd"} <= set(result)
        assert result["tokens"] > 0
    retrieve = next(e for e in stream if e["type"] == "step" and e["agent"] == "retrieve")
    assert retrieve["docs"] and retrieve["docs"][0]["id"].startswith("d")
    guarded_writer = next(
        e for e in stream if e["type"] == "step" and e["side"] == "guarded" and e["agent"] == "writer"
    )
    assert guarded_writer["checks"] and {"diff", "changed"} <= set(guarded_writer["checks"][0])
    plain_writer = next(e for e in stream if e["type"] == "step" and e["side"] == "plain" and e["agent"] == "writer")
    assert plain_writer["checks"] == []
    assert not [e for e in stream if e["type"] == "error"]


def test_ask_free_question_uses_the_stage_judge(client):
    stream = events(
        client.post("/api/ask", json={"question": "Who founded Kestrel?", "mode": "demo", "protection": "writer"})
    )
    results = [e["result"] for e in stream if e["type"] == "result"]
    assert len(results) == 2
    assert all(result["correct"] is None and "unsupported" in result for result in results)


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"question": "q", "mode": "saved"}, 400),
        ({"question": "q", "mode": "demo", "protection": "nope"}, 400),
        ({"question": "q", "mode": "live"}, 400),
        ({"question": "q", "mode": "demo", "case_id": "zz99"}, 404),
        ({"question": "", "mode": "demo"}, 422),
    ],
)
def test_ask_rejects_bad_requests(client, body, status):
    assert client.post("/api/ask", json=body).status_code == status


def test_saved_returns_both_records_shaped_for_replay(client):
    saved = client.get("/api/saved", params={"case_id": "c01", "protection": "opt+guardian"}).json()
    assert saved["config"] == "team+opt+guardian"
    assert saved["plain"]["config"] == "team" and saved["guarded"]["config"] == "team+opt+guardian"
    for side in ("plain", "guarded"):
        assert [step["agent"] for step in saved[side]["steps"]] == ["retrieve", "researcher", "analyst", "writer"]
        assert saved[side]["steps"][0]["docs"]
        assert "cost_usd" in saved[side]["result"]


def test_saved_handles_missing_configs_and_cases(client):
    missing = client.get("/api/saved", params={"case_id": "c01", "protection": "all-rewrite"}).json()
    assert missing["plain"] is not None and missing["guarded"] is None
    assert client.get("/api/saved", params={"case_id": "c90", "protection": "all"}).status_code == 404


def test_saved_without_a_results_file_is_404(empty_client):
    assert empty_client.get("/api/saved", params={"case_id": "c01"}).status_code == 404


def test_results_summarise_each_experiment(client):
    payload = client.get("/api/results").json()
    assert payload["files"] == {"C1": True, "C2": True, "C3": False}
    c1 = payload["C1"]
    assert c1["configs"][0] == "team" and c1["cases"] == 3
    row = c1["summary"][0]
    assert {"cc", "cc_lo", "cc_hi", "halluc", "tokens", "usd", "label"} <= set(row)
    assert {p["metric"] for p in c1["paired"]} == {"c&c", "halluc"}
    assert all(isinstance(p["significant"], bool) for p in c1["paired"])
    assert c1["by_category"] and isinstance(c1["examples"], list)
    cascade = payload["C2"]["cascade"]
    assert {row["placement"] for row in cascade} == {"team", "team+opt+guardian", "team+opt+guardian+critic"}
    assert "C3" not in payload


def test_results_without_files_are_empty_not_errors(empty_client):
    payload = empty_client.get("/api/results").json()
    assert payload["files"] == {"C1": False, "C2": False, "C3": False}
    assert "C1" not in payload


def test_examples_pick_cases_the_guard_fixed():
    def record(config, hallucinated, clean):
        return {"config": config, "id": "c01", "run": 0, "category": "conflicting_sources", "question": "q",
                "answer": config, "hallucinated": hallucinated, "correct": clean, "clean_and_correct": clean,
                "trace": {"checks": [{"agent": "writer", "before": "45 min", "after": "52", "notes": []}]}}  # fmt: skip

    found = server.examples([record("team", True, False), record("team+guard", False, True)])
    assert len(found) == 1
    assert found[0]["plain"]["answer"] == "team" and found[0]["guarded"]["answer"] == "team+guard"
    assert found[0]["changes"] == 1 and found[0]["gold"]
    assert server.examples([record("team", False, True), record("team+guard", False, True)]) == []


def test_diff_and_json_helpers():
    assert server.diff_ops("flies 45 minutes", "flies 52 minutes") == [
        ["eq", "flies"],
        ["del", "45"],
        ["ins", "52"],
        ["eq", "minutes"],
    ]
    cleaned = server.jsonable({"a": math.nan, "b": [1.5, math.inf]})
    assert cleaned == {"a": None, "b": [1.5, None]}


def test_root_points_to_the_separate_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "html" in response.headers["content-type"]
    assert "5173" in response.text
