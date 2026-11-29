"""ClaimCheck: cheap gate, verdicts applied by code, formatting kept, fail-safe; guard defaults and async."""

from __future__ import annotations

import asyncio

import pytest

from halshield import ABSTAIN_MSG, ClaimCheck, guard
from halshield.layers.claim_check import names_in, split_spans

from fakes import FakeLLM


def chat_prompts(llm: FakeLLM) -> list[str]:
    return [prompt for label, prompt, _ in llm.prompts if "Sentences from the agent's output" in prompt]


def verdicts(*items: dict):
    return lambda prompt: {"verdicts": list(items)}


def test_grounded_sentence_costs_no_llm_call(docs):
    llm = FakeLLM(verdicts())
    checker = ClaimCheck(docs, llm=llm)
    result = checker.check("How long does the K2 fly?", "The K2 drone flies for up to 38 minutes on a single charge.")
    assert result.text == "The K2 drone flies for up to 38 minutes on a single charge." and result.changes == []
    assert chat_prompts(llm) == [] and result.llm_calls == 0


def test_wrong_value_is_fixed_in_place_keeping_citation_and_format(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "wrong", "wrong": "60", "correct": "38"}))
    text = "**Flight:** The K2 drone flies for up to 60 minutes on a single charge [d1].\n\nAsk me anything!"
    result = ClaimCheck(docs, llm=llm).check("How long does the K2 fly?", text)
    assert result.text == (
        "**Flight:** The K2 drone flies for up to 38 minutes on a single charge [d1].\n\nAsk me anything!"
    )
    assert len(chat_prompts(llm)) == 1 and "60 minutes" in chat_prompts(llm)[0]
    assert "Ask me anything" not in chat_prompts(llm)[0]  # not a claim: never sent


def test_unsupported_line_is_removed_and_only_suspects_are_sent(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "unsupported"}))
    text = (
        "- The K2 drone flies for up to 38 minutes on a single charge.\n- It was designed by NASA engineers in Houston."
    )
    result = ClaimCheck(docs, llm=llm).check("Tell me about the K2", text)
    assert result.text == "- The K2 drone flies for up to 38 minutes on a single charge."
    sent = chat_prompts(llm)[0]
    assert "NASA" in sent and "38 minutes on a single" not in sent.split("Sentences from")[1]


def test_correction_not_found_in_documents_removes_instead_of_inventing(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "wrong", "wrong": "60", "correct": "45"}))
    result = ClaimCheck(docs, llm=llm).check("q", "The K2 flies for 60 minutes. Kestrel Robotics was founded in 2014.")
    assert result.text == "Kestrel Robotics was founded in 2014."


def test_cheap_effort_makes_no_llm_call(docs):
    llm = FakeLLM()
    text = "The K2 drone flies for up to 38 minutes on a single charge. It succeeds the K7 made by Paul Weber."
    result = ClaimCheck(docs, effort="cheap", llm=llm).check("q", text)
    assert result.text == "The K2 drone flies for up to 38 minutes on a single charge."
    assert chat_prompts(llm) == [] and "K7" in result.changes[0]
    soft = ClaimCheck(docs, effort="cheap", llm=llm).check("q", "The K2 is popular with the CTO.")
    assert soft.text == "The K2 is popular with the CTO." and soft.flags  # unverified, flagged, kept


def test_flag_mode_reports_without_editing(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "unsupported"}))
    text = "The K2 flies for 60 minutes."
    result = ClaimCheck(docs, mode="flag", llm=llm).check("q", text)
    assert result.text == text and "removed" in result.changes[0]


def test_failure_keeps_the_text(docs):
    def broken(prompt):
        raise RuntimeError("API down")

    text = "The K2 flies for 60 minutes."
    result = ClaimCheck(docs, llm=FakeLLM(broken)).check("q", text)
    assert result.text == text and "check failed" in result.flags[0]


def test_everything_removed_becomes_abstention(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "unsupported"}))
    assert ClaimCheck(docs, llm=llm).check("q", "Great question! The K2 flies for 60 minutes.").text == ABSTAIN_MSG


def test_thorough_sends_every_claim(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "supported"}))
    result = ClaimCheck(docs, effort="thorough", llm=llm).check(
        "q", "The K2 drone flies for up to 38 minutes on a single charge."
    )
    assert len(chat_prompts(llm)) == 1 and result.changes == []


def test_helpers():
    assert names_in("The K3 Lite was made by Kestrel Robotics.") >= {"K3", "Lite", "Kestrel Robotics"}
    text = "One [d1]. Two!\n- Three"
    assert [text[a:b].strip() for a, b in split_spans(text)] == ["One [d1].", "Two!", "- Three"]
    with pytest.raises(ValueError):
        ClaimCheck(llm=FakeLLM())
    with pytest.raises(ValueError):
        ClaimCheck({"d": "x"}, effort="max", llm=FakeLLM())


def test_guard_default_is_claim_check_and_survives_errors(docs):
    def broken(prompt):
        raise RuntimeError("API down")

    node = guard(lambda state: {"answer": "The K2 flies for 60 minutes."}, sources=docs, flags="review",
                 llm=FakeLLM(broken))  # fmt: skip
    output = node({"question": "q"})
    assert output["answer"] == "The K2 flies for 60 minutes." and "check failed" in output["review"][0]


def test_guard_raises_when_asked(docs):
    def boom(state):
        return {"answer": object()}  # not text: nothing to check, passes through

    assert guard(boom, sources=docs, llm=FakeLLM(), on_error="raise")({"question": "q"})["answer"] is not None


def test_guard_wraps_async_nodes(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "wrong", "wrong": "60", "correct": "38"}))

    async def writer(state):
        return {"answer": "The K2 drone flies for up to 60 minutes on a single charge."}

    guarded = guard(writer, sources=docs, llm=llm)
    output = asyncio.run(guarded({"question": "q"}))
    assert output["answer"] == "The K2 drone flies for up to 38 minutes on a single charge."


class FakeChecker:
    """Scores 0.95 when the claim's last word is in the premise, else 0.05."""

    name = "fake"

    def __init__(self):
        self.calls = []

    def score(self, pairs):
        self.calls.append(list(pairs))
        return [0.95 if claim.rstrip(".").split()[-1].lower() in premise.lower() else 0.05 for premise, claim in pairs]


def as_checker(fake):
    from halshield import SupportChecker

    class Wrapped(SupportChecker):
        name = "fake"

        def score(self, pairs):
            return fake.score(pairs)

    return Wrapped()


def test_local_checker_clears_suspects_so_the_llm_is_not_called(docs):
    llm, fake = FakeLLM(verdicts()), FakeChecker()
    text = "To steer around shelves and forklifts, the K3 uses its lidar."  # low word overlap: suspicious
    result = ClaimCheck(docs, llm=llm, checker=as_checker(fake)).check("q", text)
    assert fake.calls and result.text == text and chat_prompts(llm) == []


def test_local_checker_rejections_are_removed_in_cheap_mode_and_sent_to_the_llm_otherwise(docs):
    text = "The K3 drone flies with a smile on rainy Tuesdays."
    cheap = ClaimCheck(docs, effort="cheap", llm=FakeLLM(), checker=as_checker(FakeChecker())).check("q", text)
    assert cheap.text == ABSTAIN_MSG and "fake found no support" in cheap.changes[0]
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "supported"}))
    balanced = ClaimCheck(docs, llm=llm, checker=as_checker(FakeChecker())).check("q", text)
    assert balanced.text == text and len(chat_prompts(llm)) == 1


def test_computed_numbers_skip_the_local_checker(docs):
    fake = FakeChecker()
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "supported"}))
    ClaimCheck(docs, llm=llm, checker=as_checker(fake)).check("q", "Two K2 drones fly 76 minutes in total.")
    assert fake.calls == [] and len(chat_prompts(llm)) == 1


def test_a_broken_local_checker_falls_back_to_the_llm(docs):
    from halshield import SupportChecker

    class Broken(SupportChecker):
        def score(self, pairs):
            raise OSError("model not downloaded")

    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "supported"}))
    result = ClaimCheck(docs, llm=llm, checker=Broken()).check("q", "The K3 drone flies with a smile on Tuesdays.")
    assert len(chat_prompts(llm)) == 1 and "local checker unavailable" in result.flags[0]


def test_get_checker():
    from halshield import HHEMChecker, MiniCheckChecker, get_checker

    assert get_checker(None) is None
    assert isinstance(get_checker("minicheck"), MiniCheckChecker) and isinstance(get_checker("hhem"), HHEMChecker)
    with pytest.raises(ValueError):
        get_checker("gpt5")


# --- regressions found in the first real pilot ----------------------------------------------------------------


def test_fix_is_applied_through_markdown(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "wrong", "wrong": "60 minutes", "correct": "38 minutes"}))
    text = "On a single charge the K2 drone flies for up to **60 minutes**."
    assert (
        ClaimCheck(docs, llm=llm).check("q", text).text
        == "On a single charge the K2 drone flies for up to **38 minutes**."
    )
    # the model quotes the sentence without its markup, as it saw it: still applied
    whole = "On a single charge the K2 drone flies for up to 60 minutes."
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "wrong", "wrong": whole, "correct": whole.replace("60", "38")}))
    assert (
        ClaimCheck(docs, llm=llm).check("q", text).text == "On a single charge the K2 drone flies for up to 38 minutes."
    )


def test_a_correction_that_cannot_be_located_removes_the_sentence(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "wrong", "wrong": "sixty", "correct": "38"}))
    text = "Kestrel Robotics was founded in 2014. The K2 flies for 60 minutes."
    assert ClaimCheck(docs, llm=llm).check("q", text).text == "Kestrel Robotics was founded in 2014."


def test_headings_and_meta_lines_are_not_checked_and_give_context(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "supported"}))
    text = "To determine the answer, we need to analyze the K2 notes.\nK2 Specifications:\n- Weight: 1.9 kg"
    ClaimCheck(docs, llm=llm).check("q", text)
    sent = chat_prompts(llm)[0].split("to check:\n", 1)[1]
    assert "1. Weight: 1.9 kg   (under the heading: K2 Specifications)" in sent
    assert "To determine" not in sent and "2." not in sent.split("Judge")[0]


def test_speculation_is_suspicious(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "unsupported"}))
    text = "The K2 drone flies for up to 38 minutes on a single charge. It is likely also popular in cold warehouses."
    result = ClaimCheck(docs, llm=llm).check("q", text)
    assert result.text == "The K2 drone flies for up to 38 minutes on a single charge."


def test_statements_that_information_is_missing_are_never_sent_or_removed(docs):
    llm = FakeLLM(verdicts({"sentence": 1, "verdict": "unsupported"}))
    text = (
        "There is no specific mention of who led technology at Kestrel when the K3 launched. "
        "The notes do not specify the exact number of drones Baltic Freight Lines operates."
    )
    result = ClaimCheck(docs, llm=llm).check("q", text)
    assert result.text == text and chat_prompts(llm) == []


def test_premise_check_corrects_and_removes_accepting_sentences(docs):
    from halshield import PremiseCheck

    def script(prompt):
        if "go along with the false premise" in prompt:
            return {"accepting": [1]}
        return {"false_premise": True, "correction": "The K3 was never withdrawn."}

    checker = PremiseCheck(docs, llm=FakeLLM(script))
    fixed, notes = checker.check(
        "Why was the K3 withdrawn?", "The reasons for the withdrawal were not disclosed. The K3 has lidar."
    )
    assert fixed == "The K3 was never withdrawn. The K3 has lidar." and "false premise" in notes[0]
    quiet = FakeLLM(script)
    assert PremiseCheck(docs, llm=quiet).check("How long does the K2 fly?", "38 minutes.")[1] == []
    assert not [p for p in quiet.prompts if "false premise" in p[1].lower() or "take for granted" in p[1]]


def test_judge_ignores_not_given_statements_it_flags():
    from evaluation import Bench, HallucinationJudge

    bench = Bench.load("test_workflow/bench_large.json")
    case = next(c for c in bench.cases if c.id == "c07")
    llm = FakeLLM(lambda prompt: {"unsupported": ["The current fleet size is not given."], "abstained": True,
                                  "trap_triggered": False, "correct": True})  # fmt: skip
    verdict = HallucinationJudge(llm, bench.docs).grade(case, "The current fleet size is not given.")
    assert not verdict.hallucinated and verdict.unsupported == ()


def test_long_texts_are_checked_in_parallel_batches(docs):
    llm = FakeLLM(verdicts())
    text = " ".join(f"The K2 flies for {60 + i} minutes." for i in range(5))
    result = ClaimCheck(docs, llm=llm, batch_size=2).check("q", text)
    assert len(chat_prompts(llm)) == 3 and result.llm_calls == 3 and result.text == text


def test_premise_detection_runs_with_the_node_and_only_a_false_premise_costs_a_second_call(docs):
    from halshield import PremiseCheck

    calls = []

    def script(prompt):
        calls.append("apply" if "go along with the false premise" in prompt else "detect")
        return {"false_premise": False, "correction": None}

    layer = PremiseCheck(docs, llm=FakeLLM(script))
    output = layer.run({"question": "Why was the K3 withdrawn?"}, lambda state: {"answer": "Because."})
    assert output == {"answer": "Because."} and calls == ["detect"]
    layer.run({"question": "How long does the K2 fly?"}, lambda state: {"answer": "38 minutes."})
    assert calls == ["detect"]  # no presupposition cue: no call at all


def test_effort_is_an_enum_and_accepts_its_name(docs):
    from fakes import FakeLLM
    from halshield import ClaimCheck, Effort

    assert [level.value for level in Effort] == ["cheap", "balanced", "thorough"]
    assert str(Effort.CHEAP) == "cheap"
    assert ClaimCheck(docs, llm=FakeLLM(), effort="thorough").effort is Effort.THOROUGH
    assert ClaimCheck(docs, llm=FakeLLM(), effort=Effort.CHEAP).effort is Effort.CHEAP
    assert ClaimCheck(docs, llm=FakeLLM()).effort is Effort.BALANCED
