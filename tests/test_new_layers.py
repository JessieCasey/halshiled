"""CalcCheck, arithmetic, RiskScorer, Escalate, SourceVerifier, CachedLLM and the ADAPTIVE level."""

from __future__ import annotations

import pytest

from halshield import (
    ABSTAIN_MSG,
    CachedLLM,
    CalcCheck,
    CoVe,
    Escalate,
    Protection,
    RiskScorer,
    Shield,
    SourceVerifier,
)
from halshield.arithmetic import ExpressionError, close, evaluate, format_like, number_mentions, parse_number
from halshield.layers.calc_check import derived_numbers

from fakes import FakeLLM, RecordingNode

# --- arithmetic ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [("84,000", 84000), ("84 000", 84000), ("2.8", 2.8), ("1.5k", 1500), ("45 million", 45e6), ("7", 7)],
)
def test_parse_number(text, value):
    assert parse_number(text) == value


def test_number_mentions_skip_names_and_citations():
    found = number_mentions("The K3 Lite costs 2,000 euros [d20] and flies 40 min [d14].")
    assert [value for _, value in found] == [2000, 40]


@pytest.mark.parametrize(
    ("expression", "value"),
    [("18000*3 + 5*2000*3", 84000), ("4.5 * 0.621371", 4.5 * 0.621371), ("max(2, 3) - min(1, 5)", 2), ("-(2**3)", -8)],
)
def test_evaluate(expression, value):
    assert evaluate(expression) == pytest.approx(value)


@pytest.mark.parametrize(
    "expression", ["__import__('os')", "x + 1", "'a' * 3", "2 ** 1000", "1/0", "(1).real", "", "84,000 + 1"]
)
def test_evaluate_refuses_anything_but_arithmetic(expression):
    with pytest.raises(ExpressionError):
        evaluate(expression)


def test_close_respects_written_precision():
    assert close(2.8, 2.796, "2.8") and not close(2.8, 2.6, "2.8")
    assert close(84000, 84000.0, "84,000") and not close(84000, 106500, "84,000")
    assert format_like(106500, "84,000") == "106,500" and format_like(2.79, "2.8") == "2.8"


def test_derived_numbers_ignores_stated_values_and_years():
    context = "[d20] Atlas costs 18,000 euros per year. Each K3 Lite adds 2,000 euros."
    answer = "In 2024 the total is 84,000 euros: 18,000 per year [d20] for three years."
    assert derived_numbers(answer, context, "five drones") == [("84,000", 84000)]


# --- CalcCheck -----------------------------------------------------------------------------------

PRICE_CONTEXT = "[d20] Atlas costs 18000 euros per warehouse per year. Each leased K3 Lite adds 2000 euros per year."


def recompute(value: str) -> dict:
    return {"checks": [{"value": value, "quantity": "total", "expression": "(18000+5*2000)*3"}]}


PRICE_QUESTION = "What do five K3 Lite drones in one warehouse cost over the three-year minimum term?"


def test_calc_check_fixes_a_wrong_total():
    llm = FakeLLM(
        lambda prompt: {"checks": [{"value": "90,000", "quantity": "total", "expression": "(18000+5*2000)*3"}]}
    )
    node = RecordingNode(answer="The total is 90,000 euros [d20].", sources=["d20"], confidence=0.9,
                         context=[PRICE_CONTEXT])  # fmt: skip
    output = CalcCheck(llm=llm).run({"question": PRICE_QUESTION}, node)
    assert output["answer"] == "The total is 84,000 euros [d20]."
    assert output["confidence"] == 0.6 and output["flags"] == ["calc_check: answer revised"]


def test_calc_check_keeps_a_right_total_and_skips_answers_without_computed_values():
    llm = FakeLLM(
        lambda prompt: {"checks": [{"value": "84,000", "quantity": "total", "expression": "(18000+5*2000)*3"}]}
    )
    node = RecordingNode(answer="The total is 84,000 euros [d20].", sources=["d20"], context=[PRICE_CONTEXT])
    assert CalcCheck(llm=llm).run({"question": PRICE_QUESTION}, node)["answer"] == "The total is 84,000 euros [d20]."
    quiet = FakeLLM()
    plain = RecordingNode(answer="Atlas costs 18,000 euros a year [d20].", sources=["d20"], context=[PRICE_CONTEXT])
    CalcCheck(llm=quiet).run({"question": "q"}, plain)
    assert quiet.prompts == []  # nothing computed: no LLM call


def test_calc_check_ignores_expressions_with_made_up_inputs():
    llm = FakeLLM(lambda prompt: {"checks": [{"value": "90,000", "quantity": "total", "expression": "30000*3"}]})
    node = RecordingNode(answer="The total is 90,000 euros [d20].", sources=["d20"], context=[PRICE_CONTEXT])
    assert CalcCheck(llm=llm).run({"question": PRICE_QUESTION}, node)["answer"] == "The total is 90,000 euros [d20]."


def test_calc_check_can_drop_instead_of_fix():
    llm = FakeLLM(
        lambda prompt: {"checks": [{"value": "90,000", "quantity": "total", "expression": "(18000+5*2000)*3"}]}
    )
    node = RecordingNode(answer="Atlas is billed yearly [d20]. The total is 90,000 euros [d20].", sources=["d20"],
                         context=[PRICE_CONTEXT])  # fmt: skip
    output = CalcCheck(fix=False, llm=llm).run({"question": PRICE_QUESTION}, node)
    assert output["answer"] == "Atlas is billed yearly [d20]."


# --- RiskScorer and Escalate ---------------------------------------------------------------------


def test_risk_signals():
    scorer = RiskScorer()
    founder = {"answer": "Mira Okonkwo founded it [d1].", "confidence": 0.95, "context": ["[d1] Mira"]}
    safe = scorer.assess({"question": "Who founded Kestrel?"}, founder)
    assert safe.score == 0 and safe.signals == ()
    risky = scorer.assess(
        {"question": "Why was the K3 recalled, and how many units in total?"},
        {"answer": "It was recalled [d1]. 270 units in total [d1][d2].", "confidence": 0.6,
         "flags": ["grounding: dropped uncited 'x'"], "context": ["[d1] 210 units", "[d2] 4 x 15"]},
    )  # fmt: skip
    assert set(risky.signals) == {
        "low_confidence", "dropped_sentences", "derived_numbers", "aggregate_question", "premise_question",
        "multi_source",
    }  # fmt: skip
    assert scorer.assess({"question": "q"}, {"answer": ABSTAIN_MSG}).signals == ("abstained",)
    with pytest.raises(ValueError, match="unknown risk signals"):
        RiskScorer(weights={"vibes": 1.0})


def test_escalate_accepts_safe_answers_without_extra_calls():
    llm = FakeLLM()
    node = RecordingNode(answer="Mira founded it [d1].", sources=["d1"], confidence=0.95, context=["[d1] Mira"])
    output = Escalate([CoVe(llm=llm)]).run({"question": "Who founded Kestrel?"}, node)
    assert output["escalated"] is False and llm.prompts == [] and len(node.calls) == 1
    assert output["flags"][-1].startswith("escalate: risk=0.00") and output["flags"][-1].endswith("accepted")


def test_escalate_checks_risky_answers_without_rerunning_the_writer():
    llm = FakeLLM(lambda prompt: {"checks": []})
    node = RecordingNode(answer="Maybe 270 [d1][d2].", sources=["d1", "d2"], confidence=0.5, context=["[d1] a"])
    output = Escalate([CoVe(llm=llm)]).run({"question": "How many drones in total?"}, node)
    assert output["escalated"] is True and output["risk"] >= 1
    assert len(node.calls) == 1  # CoVe revised the recorded answer: no second writer call
    assert llm.labels() == ["cove"]


def test_adaptive_level_builds_grounding_then_escalation(docs):
    layers = Protection.ADAPTIVE.layers(docs, llm=FakeLLM())
    assert [type(layer).__name__ for layer in layers] == ["RAGGrounding", "Escalate"]
    assert [type(layer).__name__ for layer in layers[1].layers] == ["CalcCheck", "CoVe", "Critic", "Abstain"]
    Shield("adaptive", sources=docs, llm=FakeLLM(), escalate_at=2.0)


# --- SourceVerifier ------------------------------------------------------------------------------


def test_source_verifier_checks_against_documents_not_notes(docs):
    def script(prompt: str) -> dict:
        assert "flies for up to 38 minutes" in prompt  # the primary document was retrieved
        assert "[f1] The K2 flies 60 minutes" not in prompt  # the upstream note is not evidence
        return {"issues": ["60 minutes"], "answer": "The K2 flies 38 minutes [f1].", "confidence": 0.8}

    verifier = SourceVerifier(docs, llm=FakeLLM(script))
    node = RecordingNode(answer="The K2 flies 60 minutes [f1].", sources=["f1"], confidence=0.9,
                         context=["[f1] The K2 flies 60 minutes [d1]."])  # fmt: skip
    output = verifier.run({"question": "How long does the K2 fly?"}, node)
    assert output["answer"] == "The K2 flies 38 minutes [f1]." and output["confidence"] == 0.8


def test_source_verifier_needs_exactly_one_source(docs):
    with pytest.raises(ValueError):
        SourceVerifier(llm=FakeLLM())


# --- CachedLLM -----------------------------------------------------------------------------------


def test_cached_llm_caches_only_deterministic_calls(tmp_path):
    inner = FakeLLM(lambda prompt: {"ok": True})
    cached = CachedLLM(inner, tmp_path / "cache.sqlite")
    assert cached.json("p", "judge") == {"ok": True} and cached.json("p", "judge") == {"ok": True}
    assert len(inner.prompts) == 1 and cached.hits == 1
    cached.chat("p", "judge", temperature=0.7)
    cached.chat("p", "judge", temperature=0.7)
    assert len(inner.prompts) == 3
    reopened = CachedLLM(FakeLLM(lambda prompt: {"ok": False}), tmp_path / "cache.sqlite")
    assert reopened.json("p", "judge") == {"ok": True}  # persisted on disk
    other = cached.with_model("other")
    assert other.json("p", "judge") == {"ok": True} and other.hits == 0  # keyed by model


def test_calc_check_accepts_unit_factors_and_percentages():
    from halshield.layers.calc_check import is_known_input

    known = {4.5, 5.0, 18000.0}
    assert is_known_input(0.621371, known) and is_known_input(0.05, known) and is_known_input(3, known)
    assert not is_known_input(37.0, known)
    llm = FakeLLM(lambda prompt: {"checks": [{"value": "3.1", "quantity": "miles", "expression": "4.5 * 0.621371"}]})
    node = RecordingNode(answer="About 3.1 miles [d16].", sources=["d16"], context=["[d16] range 4.5 km"])
    assert CalcCheck(llm=llm).run({"question": "How many miles?"}, node)["answer"] == "About 2.8 miles [d16]."
