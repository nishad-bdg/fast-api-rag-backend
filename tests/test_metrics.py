import pytest

from evaluation.metrics import has_facts, is_abstention, retrieval_metrics


def test_retrieval_metrics_rank_two():
    corpus = ["alpha", "the  Answer is\nhere", "gamma"]
    scores = retrieval_metrics([corpus[0], corpus[1]], corpus, ["answer is here"])
    assert scores["hit_rate"] == scores["recall"] == 1
    assert scores["precision"] == scores["mrr"] == 0.5
    assert scores["ndcg"] == pytest.approx(0.6309, abs=1e-4)


def test_partial_recall_and_miss():
    assert retrieval_metrics(["one"], ["one", "two"], ["one", "two"])["recall"] == 0.5
    assert retrieval_metrics(["x"], ["x"], ["missing"])["ndcg"] == 0


def test_has_facts_matches_whole_tokens_only():
    assert has_facts("It costs 3,900 euros for 14 hours.", ["3900", "14"])
    assert not has_facts("It lasts 14 hours", ["4"])
    assert not has_facts("It weighs 4.2 kg", ["4"])


def test_is_abstention():
    assert is_abstention("I don't know.")
    assert is_abstention("I do not know the salary.")
    assert not is_abstention("It is 14 characters.")
