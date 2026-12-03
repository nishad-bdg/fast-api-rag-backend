import pytest


@pytest.mark.parametrize(
    "name,content", [("a.exe", b"x"), ("empty.txt", b""), ("broken.pdf", b"not a pdf")]
)
def test_unusable_upload_is_rejected(upload, name, content):
    assert upload(name, content).status_code == 400


def test_oversized_upload_is_rejected(upload):
    assert upload("big.txt", b"x" * (10 * 1024 * 1024 + 1)).status_code == 413
