import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# validated ordinal blue ramp (light to dark = small to large chunks) and categorical pair
ORDINAL = ["#86b6ef", "#5598e7", "#2a78d6", "#104281"]
PAIR = ["#257de0", "#f47230"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#86b6ef", "#2a78d6", "#104281"])
MARKERS = ["o", "s", "^", "D"]

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e5e5e5", "axes.edgecolor": "#999999", "font.size": 10,
})


def _lines(rows, metrics, title, path, ks):
    """One panel per metric, k on x, one line per chunk size."""
    sizes = sorted({r["chunk_size"] for r in rows})
    columns = 3
    height = -(-len(metrics) // columns)
    figure, axes = plt.subplots(height, columns, figsize=(13, 3.6 * height), squeeze=False)
    for axis, (key, label) in zip(axes.flat, metrics):
        for size, color, marker in zip(sizes, ORDINAL, MARKERS):
            points = sorted((r["k"], r[key]) for r in rows if r["chunk_size"] == size)
            axis.plot(*zip(*points), color=color, marker=marker, linewidth=2,
                      markersize=6, label=f"{size} chars")
        axis.set(title=label, xlabel="k (chunks retrieved)", xticks=ks, ylim=(0, 1.05))
    for axis in axes.flat[len(metrics):]:
        axis.axis("off")
    figure.legend(*axes.flat[0].get_legend_handles_labels(), title="Chunk size",
                  loc="lower center", ncol=len(sizes), frameon=False)
    figure.suptitle(title, fontsize=13)
    figure.tight_layout(rect=(0, 0.09 if height > 1 else 0.15, 1, 0.95))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _heatmaps(rows, panels, rows_key, row_label, columns_key, column_label, title, path):
    figure, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4), squeeze=False)
    ys = sorted({r[rows_key] for r in rows})
    xs = sorted({r[columns_key] for r in rows})
    for axis, (key, label) in zip(axes.flat, panels):
        values = {(r[rows_key], r[columns_key]): r[key] for r in rows}
        grid = [[values[y, x] for x in xs] for y in ys]
        axis.imshow(grid, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i, line in enumerate(grid):
            for j, value in enumerate(line):
                axis.text(j, i, f"{value:.2f}", ha="center", va="center",
                          color="white" if value > 0.6 else "#191919")
        axis.grid(False)
        axis.set(title=label, xlabel=column_label, ylabel=row_label,
                 xticks=range(len(xs)), xticklabels=xs, yticks=range(len(ys)), yticklabels=ys)
    figure.suptitle(title, fontsize=13)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _embedding_bars(rows, settings, path):
    metrics = [("hit_rate", "Hit rate"), ("recall", "Recall"), ("precision", "Precision"),
               ("mrr", "MRR"), ("ndcg", "nDCG")]
    models = sorted({r["embedding_model"] for r in rows}, reverse=True)  # small first
    figure, axis = plt.subplots(figsize=(10, 4.2))
    for index, (model, color) in enumerate(zip(models, PAIR)):
        row = next(r for r in rows if r["embedding_model"] == model
                   and r["chunk_size"] == settings.chunk_size
                   and r["chunk_overlap"] == settings.chunk_overlap and r["k"] == 4)
        bars = axis.bar([x + (index - 0.5) * 0.38 for x in range(len(metrics))],
                        [row[key] for key, _ in metrics], width=0.36, color=color, label=model)
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    axis.set(xticks=range(len(metrics)), xticklabels=[label for _, label in metrics],
             ylim=(0, 1.15), title=f"Embedding models at the app defaults "
             f"(chunk {settings.chunk_size}/{settings.chunk_overlap}, k=4)")
    axis.grid(axis="x", visible=False)
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def draw(retrieval, answers, settings, out):
    ks = sorted({r["k"] for r in retrieval})
    current = [r for r in retrieval if r["embedding_model"] == settings.embedding_model]
    at_20 = [r for r in current if r["overlap_ratio"] == 0.2]
    _lines(at_20, [("hit_rate", "Hit rate"), ("recall", "Recall"), ("precision", "Precision"),
                   ("mrr", "MRR"), ("ndcg", "nDCG")],
           f"Retrieval, {settings.embedding_model}, overlap 20%", out / "retrieval_by_k.png", ks)
    _heatmaps([r for r in current if r["k"] == 4],
              [("recall", "Recall@4"), ("mrr", "MRR@4"), ("ndcg", "nDCG@4")],
              "chunk_size", "Chunk size", "overlap_ratio", "Overlap ratio",
              "Retrieval: chunk size x overlap (k=4)", out / "retrieval_overlap.png")
    _embedding_bars(retrieval, settings, out / "embedding_models.png")
    _lines(answers, [("correctness", "Correctness (judge)"), ("facts_match", "Key facts present"),
                     ("faithfulness", "Faithfulness (judge)"), ("relevance", "Relevance (judge)"),
                     ("refusal_accuracy", "Refuses unanswerable"),
                     ("false_refusals", "False refusals (lower is better)")],
           f"Answers, {settings.chat_model}, overlap 20%", out / "answers_by_k.png", ks)
    _heatmaps(answers,
              [("correctness", "Correctness"), ("faithfulness", "Faithfulness"),
               ("refusal_accuracy", "Refusal accuracy")],
              "chunk_size", "Chunk size", "k", "k", "Answer quality: chunk size x k",
              out / "answers_heatmap.png")
