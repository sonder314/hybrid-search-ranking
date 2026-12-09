"""Offline check of the lexical baseline, fusion and metric conventions."""

from math import isclose, log2

from ranking import build_bm25_index, bm25_score_query, rank_scores, rrf_fusion, evaluate_run

docs = {"a": "desk lamp", "b": "table lamp", "c": "winter jacket"}
ranked = rank_scores(bm25_score_query("desk lamp", build_bm25_index(docs)))
assert [doc for doc, score in ranked] == ["a", "b"]
combined = rrf_fusion([ranked, [("b", 1.0), ("a", 0.1)]])
assert [doc for doc, score in combined] == ["a", "b"]
summary, _ = evaluate_run({"q": combined}, {"q": {"a": 2, "c": 1}}, ["q"])
assert isclose(summary["mean_nDCG@10"], 3 / (3 + 1 / log2(3)))
assert summary["MRR"] == 1
# The historical AP denominator counts retrieved relevant items (one here).
assert summary["MAP"] == 1
print("Lexical retrieval, deterministic fusion and metric checks passed.")
