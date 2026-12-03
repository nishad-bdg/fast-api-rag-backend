from app.api.deps import get_results_dir
from app.main import app


def test_missing_results_is_404(client, tmp_path):
    app.dependency_overrides[get_results_dir] = lambda: tmp_path
    assert client.get("/evaluation").status_code == 404


def test_returns_parsed_results(client, tmp_path):
    (tmp_path / "retrieval.csv").write_text(
        "embedding_model,chunk_size,chunk_overlap,overlap_ratio,k,chunks,hit_rate,recall,precision,mrr,ndcg\n"
        "m,400,80,0.2,4,16,1.0,1.0,0.25,0.9,0.9\n")
    (tmp_path / "answers.csv").write_text(
        "chunk_size,chunk_overlap,k,correctness,facts_match,faithfulness,relevance,"
        "refusal_accuracy,false_refusals,context_chars\n400,80,4,1.0,1.0,,1.0,1.0,0.0,1300\n")
    (tmp_path / "answers_detail.csv").write_text(
        "chunk_size,k,question,expected,answer,abstained,correct\n400,4,q,,I don't know.,True,False\n")
    app.dependency_overrides[get_results_dir] = lambda: tmp_path

    body = client.get("/evaluation").json()
    assert body["retrieval"][0]["k"] == 4
    assert body["answers"][0]["faithfulness"] is None
    assert body["questions"][0] == {"chunk_size": 400, "k": 4, "question": "q", "expected": None,
                                    "answer": "I don't know.", "correct": False, "abstained": True}
