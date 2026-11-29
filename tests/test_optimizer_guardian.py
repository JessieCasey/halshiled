"""PromptOptimizer (cheap compression that keeps facts) and Guardian (methods for every agent)."""

from __future__ import annotations

import pytest

from halshield import CalcCheck, ClaimCheck, CoVe, Guardian, PremiseCheck, PromptOptimizer
from halshield.optimizer import clean, estimate_tokens, facts_kept

from fakes import FakeLLM

LONG = (
    "Hi there! I hope you are doing well. I have a question about your drones. "
    "We are a farm in Poltava with 120 hectares and we want to buy the K2 drone from Kestrel Robotics. "
    "How long does the K2 fly on one charge, and can it cover 40 hectares per day? "
    * 3
    + "Thanks so much for your help! Best regards, Olena"
)


def test_clean_drops_filler_narration_and_repeats_but_keeps_facts():
    repeated = "The K2 drone flies for up to 38 minutes on a single charge."
    text = (
        f"Hello!\nTo answer this question, we need to look at the notes. {repeated}\n{repeated}\n"
        "K2:\n- Price: 1,200 EUR\nK3:\n- Price: 1,200 EUR\nI hope this helps!"
    )
    result = clean(text)
    assert result == f"{repeated}\nK2:\n- Price: 1,200 EUR\nK3:\n- Price: 1,200 EUR"  # short lines may repeat
    assert facts_kept(text, result)


def test_clean_keeps_code_blocks_and_indentation():
    text = "Hello!\nConfig:\n```yaml\nmodel:\n  name: k2   # Hello!\n```\n- K2:\n    - flies 38 min\nThanks!"
    assert clean(text) == "Config:\n```yaml\nmodel:\n  name: k2   # Hello!\n```\n- K2:\n    - flies 38 min"


def test_facts_kept_checks_negations_and_counted_numbers():
    assert not facts_kept("The K2 does not support lidar.", "K2 supports lidar.")
    assert facts_kept("The K2 does not support lidar.", "K2: no lidar support.")
    assert not facts_kept("Only the K3 has lidar.", "The K3 has lidar.")
    two = "K2 price: 1,200 EUR. K3 price: 1,200 EUR."
    assert facts_kept(two, "K2 and K3: 1,200 EUR.") and not facts_kept(two, "K2 and K3: 1,200 EUR.", counted=True)


def test_optimizer_rejects_a_compression_that_drops_a_repeated_figure():
    text = "K2:\n- Price: 1,200 EUR\nK3:\n- Price: 1,200 EUR\n" + "- Kestrel Robotics ships it from Tallinn. " * 8
    llm = FakeLLM(lambda prompt: {"text": "K2, K3: 1,200 EUR. Kestrel Robotics ships from Tallinn."})
    assert PromptOptimizer(llm=llm, min_tokens=10).optimize(text).method == "rules"


def test_guardian_with_only_a_retriever_skips_the_premise_check(docs):
    from halshield import HybridRetriever

    guardian = Guardian(retriever=HybridRetriever(docs, llm=FakeLLM()), llm=FakeLLM())
    assert [type(layer) for layer in guardian.layers(final=True)] == [ClaimCheck]
    with pytest.raises(ValueError, match="premise"):
        Guardian(retriever=HybridRetriever(docs, llm=FakeLLM()), final_methods=["premise"], llm=FakeLLM())


def test_facts_kept_rejects_a_lost_number_or_name():
    original = "Kestrel Robotics sells the K2 for 1,200 EUR since 2021."
    assert facts_kept(original, "Kestrel Robotics: K2, 1,200 EUR, since 2021.")
    assert not facts_kept(original, "Kestrel Robotics: K2, since 2021.")  # price lost
    assert not facts_kept(original, "The company sells the K2 for 1,200 EUR since 2021.")  # name lost


def test_optimizer_uses_the_cheap_model_only_when_it_keeps_every_fact_and_saves_enough():
    short = (
        "Farm in Poltava, 120 hectares, buying the K2 from Kestrel Robotics: how long does the K2 fly on one "
        "charge, and can it cover 40 hectares per day?"
    )
    llm = FakeLLM(lambda prompt: {"text": short})
    optimizer = PromptOptimizer(llm=llm, min_tokens=20)
    result = optimizer.optimize(LONG)
    assert result.method == "model" and result.text == short
    assert result.saved > estimate_tokens(LONG) // 2
    assert optimizer.optimize(LONG) is result  # cached: no second call
    assert optimizer.llm.model == "gpt-4.1-nano"


@pytest.mark.parametrize(
    "reply",
    [{"text": "Farm, 120 hectares: how long does the K2 fly?"}, {"text": ""}, RuntimeError("API down")],
)
def test_optimizer_keeps_the_safe_version_when_the_model_loses_a_fact_or_fails(reply):
    def respond(prompt):
        if isinstance(reply, Exception):
            raise reply
        return reply

    result = PromptOptimizer(llm=FakeLLM(respond), min_tokens=20).optimize(LONG)
    assert result.method == "rules"
    assert "40 hectares" in result.text and "Kestrel Robotics" in result.text
    assert "Best regards" not in result.text and "Thanks so much" not in result.text


def test_optimizer_skips_the_model_for_short_text_and_when_disabled():
    llm = FakeLLM(lambda prompt: pytest.fail("no call expected"))
    assert PromptOptimizer(llm=llm).optimize("How long does the K2 fly?").method == "unchanged"
    assert PromptOptimizer(llm=llm, use_model=False).optimize(LONG).method == "rules"


def test_optimizer_node_and_wrap():
    optimizer = PromptOptimizer(llm=FakeLLM(), use_model=False)
    node = optimizer.node("question", keep_original="original")
    assert node({"question": "Hello! How long does the K2 fly?"}) == {
        "question": "How long does the K2 fly?",
        "original": "Hello! How long does the K2 fly?",
    }
    seen = []
    wrapped = optimizer.wrap(lambda state: seen.append(state["notes"]) or {"analysis": "ok"}, keys=["notes"])
    state = {"notes": "Let's break this down. The K2 flies 38 minutes. I hope this helps!"}
    assert wrapped(state) == {"analysis": "ok"}
    assert seen == ["The K2 flies 38 minutes."]
    assert state["notes"].startswith("Let's")  # the graph's state is not changed


def test_guardian_presets_choose_methods_per_agent(docs):
    llm = FakeLLM()
    balanced = Guardian(docs, llm=llm)
    assert [type(layer) for layer in balanced.layers()] == [ClaimCheck]
    assert [type(layer) for layer in balanced.layers(final=True)] == [ClaimCheck, PremiseCheck]
    thorough = Guardian(docs, preset="thorough", llm=llm)
    assert [type(layer) for layer in thorough.layers(final=True)] == [CalcCheck, ClaimCheck, CoVe, PremiseCheck]
    assert [type(layer) for layer in thorough.layers(final=True, with_context=False)] == [ClaimCheck, PremiseCheck]
    assert balanced.layers()[0] is balanced.layers(final=True)[0]  # one shared index
    assert Guardian(docs, preset="fast", llm=llm).claims.effort == "cheap"


def test_guardian_rejects_bad_configuration(docs):
    with pytest.raises(ValueError, match="preset"):
        Guardian(docs, preset="max", llm=FakeLLM())
    with pytest.raises(ValueError, match="methods"):
        Guardian(docs, methods=["magic"], llm=FakeLLM())
    with pytest.raises(ValueError, match="sources"):
        Guardian(llm=FakeLLM())


def test_guardian_wrap_fixes_a_wrong_number_without_llm_calls(docs):
    llm = FakeLLM(lambda prompt: pytest.fail("fast preset makes no LLM calls"))
    guardian = Guardian(docs, preset="fast", llm=llm)
    writer = guardian.wrap(lambda state: {"answer": "The K2 drone flies for up to 38 minutes."}, final=True)
    assert writer({"question": "How long does the K2 fly?"}) == {"answer": "The K2 drone flies for up to 38 minutes."}


def test_optimizer_tokens_are_priced_at_the_cheap_model():
    from evaluation.costs import usage_usd, usd

    assert usage_usd("gpt-4o-mini", {"writer": 1000, "optimizer": 1000}) == pytest.approx(
        usd("gpt-4o-mini", 1000) + usd("gpt-4.1-nano", 1000)
    )
    assert usage_usd("gpt-4o-mini", {"writer": 1000}, cached=1000) < usd("gpt-4o-mini", 1000)
