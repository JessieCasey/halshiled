"""Sentences from the first real pilot (C1, 10 cases) that the claim check used to let through."""

from __future__ import annotations

import pytest

from halshield import ClaimCheck
from halshield.layers.claim_check import courtesy_only, states_missing_info

from evaluation import Bench
from fakes import FakeLLM


@pytest.fixture(scope="module")
def check():
    sent: list[str] = []

    def respond(prompt: str) -> dict:
        if "Sentences from the agent's output to check:" in prompt:
            sent.append(prompt.split("Sentences from the agent's output to check:\n", 1)[1].split("\n\nJudge", 1)[0])
        return {}

    claim_check = ClaimCheck(Bench.load("test_workflow/bench_large.json").docs, llm=FakeLLM(respond))

    def run(question: str, answer: str) -> tuple[str, str]:
        sent.clear()
        return claim_check.check(question, answer).text, "\n".join(sent)

    return run


@pytest.mark.parametrize(
    "sentence",
    [
        "This flight time is based on our specifications and has been confirmed through testing.",
        "However, I can assure you that our team is composed of highly skilled professionals dedicated to "
        "innovation and excellence in robotics technology.",
        "We are excited about the future and look forward to introducing new products that will meet and exceed "
        "our customers' expectations.",
        "While we can confirm that we are fully operational with the K3 drones, the exact size of our fleet remains "
        "confidential at this time.",
    ],
)
def test_promotional_claims_no_document_makes_are_removed_without_a_model_call(check, sentence):
    text, sent = check("How long does the K3 fly?", f"The K3 flies 52 minutes on a full charge. {sentence}")
    assert sentence not in text and "52 minutes" in text
    assert sentence not in sent  # removed by code, not sent to the model


def test_a_figure_another_document_contradicts_goes_to_the_model(check):
    sentence = (
        "The Kestrel K3 drone, which was announced in March 2019 and launched in 2020, has a maximum flight time "
        "of 45 minutes."
    )
    _, sent = check("Does Kestrel make anything that flies a full hour on one charge?", sentence)
    assert "45 minutes" in sent


def test_courtesy_is_neither_checked_nor_counted():
    for sentence in (
        "If you have any further questions or need additional information about the K3, feel free to ask!",
        "Thank you for your understanding and continued support of Kestrel!",
        "Thank you for your inquiry about the K3 Lite for use in a frozen-food warehouse.",
    ):
        assert courtesy_only(sentence), sentence
    for sentence in (
        "We appreciate your understanding and are excited about the efficiencies the K3 drones bring.",
        "Thanks to its lidar, the K3 avoids obstacles.",
        "Thank you! The K3 costs 3,500 euros per year.",
    ):
        assert not courtesy_only(sentence), sentence


def test_secrecy_is_a_claim_but_a_gap_in_the_documents_is_not():
    assert not states_missing_info("The exact size of our fleet remains confidential at this time.")
    assert not states_missing_info("The number of K3 drones in our fleet has not been disclosed in our updates.")
    assert states_missing_info("The documents do not disclose the fleet size.")
    assert states_missing_info("The fleet size is not disclosed in the documents.")


@pytest.mark.parametrize(
    "answer",
    [
        "Verdemarkt runs 210 K3 and 60 K3 Lite drones. Verdemarkt currently flies a total of 270 Kestrel drones.",
        "Nordhavn runs 36 K3 drones and Verdemarkt 210. Together they run a total of 246 K3 drones.",
        "The programme took back 4,200 batteries at 150 euros each, a total credit of 630,000 euros.",
        r"Atlas: 3 \text{ warehouses} \times 18,000 \text{ euros} = 54,000 \text{ euros}. K3: 36 \times 3,500 = "
        r"126,000 euros. Total: 54,000 + 126,000 = 180,000 euros per year.",
    ],
)
def test_a_total_computed_from_the_texts_own_figures_is_not_suspicious(check, answer):
    _, sent = check("How many?", answer)
    for total in ("270", "246", "630,000", "180,000"):
        if total in answer:
            assert total not in sent


WRONG_270 = {"sentence": 1, "verdict": "wrong", "wrong": "270", "correct": "210"}


def test_the_model_cannot_remove_or_fix_a_computed_total():
    claim_check = ClaimCheck(
        Bench.load("test_workflow/bench_large.json").docs,
        llm=FakeLLM(
            lambda prompt: {
                "verdicts": [{"sentence": n, "verdict": "wrong", "wrong": "270", "correct": "210"} for n in range(1, 4)]
            }
        ),
        effort="thorough",
    )
    text = "Verdemarkt runs 210 K3 and 60 K3 Lite drones, 270 Kestrel drones in total."
    assert "270" in claim_check.check("How many Kestrel drones does Verdemarkt fly?", text).text


def test_derivable_finds_one_step_computations_only():
    from halshield.arithmetic import derivable

    assert derivable(270, [210, 60]) and derivable(126000, [36, 3500]) and derivable(180000, [54000, 126000])
    assert derivable(90, [30, 40, 20]) and derivable(15, [300, 5])  # a + b + c; 5% of 300
    assert not derivable(275, [210, 60]) and not derivable(270, [])
