"""No network and no model download: citation checks, repair, refusal, scoring."""
import json

import pytest

import evaluate
import rag
from rag import Draft, Source

SOURCES = [Source(1, "Nora Exampleton", "resume_1.pdf", 1, "Python, Java, SQL"),
           Source(2, "Tessa Cloudwhistle", "resume_3.pdf", 1, "Docker, Kubernetes")]


@pytest.fixture
def two_sources(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda store, question, mode: SOURCES)


def model(*drafts):
    """A fake model that returns the given drafts in order and records its prompts."""
    queue, prompts = list(drafts), []

    def generate(system, user):
        prompts.append(user)
        return queue.pop(0)
    generate.prompts = prompts
    return generate


# 1- Citation checks
@pytest.mark.parametrize("answer, problem", [
    ("Tessa Cloudwhistle lists Kubernetes [2].", None),
    ("Nora Exampleton lists SQL [1]. Tessa Cloudwhistle lists Docker [2].", None),
    ("Tessa Cloudwhistle lists Kubernetes [9].", "is not one of the 2 sources"),
    ("Tessa Cloudwhistle lists Kubernetes.", "no citation"),
    ("Nora Exampleton lists SQL [1].\nTessa Cloudwhistle lists Docker.", "no citation"),
    ("Nora Exampleton lists Kubernetes [2].", "belongs to Tessa Cloudwhistle"),
    ("Tessa lists SQL [1].", "belongs to Nora Exampleton"),
])
def test_check_citations(answer, problem):
    problems = rag.check_citations(answer, SOURCES)
    assert (not problems) if problem is None else any(problem in p for p in problems)


# 2- Paths
def test_empty_retrieval_refuses_without_calling_the_model(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda store, question, mode: [])
    generate = model()
    result = rag.answer_question("anything", None, generate)
    assert (result.status, result.answer, generate.prompts) == ("refused_empty", rag.NOT_FOUND, [])


def test_model_refusal_returns_the_fixed_text(two_sources):
    result = rag.answer_question("Who studied in Haifa?", None, model(Draft(answerable=False, answer="I guess Nora")))
    assert (result.status, result.answer) == ("refused_model", rag.NOT_FOUND)


def test_bad_citation_is_repaired_once(two_sources):
    generate = model(Draft(answerable=True, answer="Tessa Cloudwhistle lists Kubernetes [9]."),
                     Draft(answerable=True, answer="Tessa Cloudwhistle lists Kubernetes [2]."))
    result = rag.answer_question("Who knows Kubernetes?", None, generate)
    assert (result.status, result.repairs) == ("answered", 1)
    assert "FAILED THESE CHECKS" in generate.prompts[1]


def test_answer_that_stays_wrong_is_rejected(two_sources):
    bad = Draft(answerable=True, answer="Nora Exampleton lists Kubernetes [2].")
    result = rag.answer_question("Who knows Kubernetes?", None, model(bad, bad))
    assert (result.status, result.answer) == ("rejected", rag.NOT_VERIFIED)


# 3- Gold set and saved report
def test_gold_set():
    gold = json.loads(evaluate.GOLD.read_text(encoding="utf-8"))
    assert len(gold) == 24
    assert sum(not q["answerable"] for q in gold) == 8
    assert all(set(q["names"]) <= set(rag.CANDIDATES.values()) for q in gold)


def test_saved_summary_matches_saved_rows():
    saved = sorted((rag.ROOT / "output").glob("evaluation*.json"))
    assert len(saved) == 2  # gpt-4o-mini and gpt-6-luna
    for path in saved:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert set(report["modes"]) == set(rag.MODES)
        for part in report["modes"].values():
            assert evaluate.summarise(part["rows"]) == part["summary"]
