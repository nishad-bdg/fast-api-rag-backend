def test_ingest_then_query(client, upload):
    ingested = upload("facts.txt", b"Paris is the capital of France.")
    assert ingested.json() == {"filename": "facts.txt", "chunks": 1}

    body = client.post("/query", json={"question": "Capital of France?"}).json()
    assert body["answer"] == "Paris"
    assert body["sources"][0]["source"] == "facts.txt"


def test_empty_question_is_rejected(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
