from pydantic import BaseModel


class RetrievalRow(BaseModel):
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    overlap_ratio: float
    k: int
    chunks: int
    hit_rate: float
    recall: float
    precision: float
    mrr: float
    ndcg: float


class AnswerRow(BaseModel):
    chunk_size: int
    chunk_overlap: int
    k: int
    correctness: float | None
    facts_match: float | None
    faithfulness: float | None
    relevance: float | None
    refusal_accuracy: float | None
    false_refusals: float | None
    context_chars: float


class QuestionResult(BaseModel):
    chunk_size: int
    k: int
    question: str
    expected: str | None
    answer: str
    correct: bool
    abstained: bool


class Defaults(BaseModel):
    embedding_model: str
    chunk_size: int
    chunk_overlap: int


class EvaluationReport(BaseModel):
    defaults: Defaults
    retrieval: list[RetrievalRow]
    answers: list[AnswerRow]
    questions: list[QuestionResult]
