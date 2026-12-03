# RAG evaluation

Data: `brightleaf-handbook.pdf` (fictional, 5 pages). 33 questions: 27 answerable, 6 not.
Models: `text-embedding-3-small` / `-large`, `gpt-4o-mini` (answers and judge), temperature 0.
Store: in-memory cosine search, not Pinecone. One run per setting.

## Headline settings

| Setting (chunk/overlap, k) | Recall | MRR | nDCG | Correctness | Faithfulness | Context chars |
|---|---|---|---|---|---|---|
| 1000/200, k=4 (app default) | 1.00 | 0.90 | 0.93 | 1.00 | 1.00 | 3004 |
| 400/80, k=4 | 1.00 | 0.94 | 0.95 | 1.00 | 1.00 | 1363 |
| 1000/200, k=1 | 0.81 | 0.81 | 0.81 | 0.78 | 0.99 | 765 |
| 200/40, k=4 | 0.87 | 0.86 | 0.87 | 0.93 | 0.95 | 619 |

## Findings

- **k matters most.** k=1 loses answers (correctness 0.78 to 0.89). From k=4, chunks of 400 or more score 1.00.
- **200-character chunks are too small.** Facts get cut apart; recall stays below 1.00 even at k=8.
- **400/80 with k=4 matches the default with 55% less context**, so it should cost less per question.
- **The larger embedding model showed no gain** at the default setting.
- **All 96 unanswerable cases were refused.** False refusals disappear from k=4.
- **Precision falls as k grows** by construction: most questions have only one relevant chunk.

## How much to trust this

- **The corpus is very small.** 1000/200 gives 8 chunks, so k=4 reads half the document and k=8 all of it.
  Perfect scores there say little. Re-run on your real documents before changing defaults.
- **Questions are single facts** written from the same document. No multi-step or paraphrase-heavy cases.
- **The judge is the same model that answers**, and it makes mistakes: it marked a correct "No, flights only
  above 6 hours" wrong, and could not detect "I don't know" (now an exact text check).
  "Key facts present" is a non-LLM cross-check.
- Differences of one or two questions (about 0.04 to 0.07) are noise.
- Overlap and the large embedding model were scored on retrieval only. Chat model and temperature were not varied.

## Graphs

![Retrieval by k](results/retrieval_by_k.png)
![Chunk size and overlap](results/retrieval_overlap.png)
![Embedding models](results/embedding_models.png)
![Answers by k](results/answers_by_k.png)
![Answers heatmap](results/answers_heatmap.png)

## Metrics

A chunk is relevant if it contains the question's evidence text.
Hit rate: any relevant chunk retrieved. Recall: share of evidence found. Precision: share of retrieved chunks
that are relevant. MRR: 1 / rank of the first relevant chunk. nDCG: rank-weighted relevance.
Correctness, faithfulness and relevance are judged by the LLM. Faithfulness excludes refusals.

Raw data: `results/retrieval.csv`, `results/answers.csv`, `results/answers_detail.csv`.
