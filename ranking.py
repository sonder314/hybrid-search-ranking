"""Lexical ranking, fusion and offline metrics from the NFCorpus experiment."""
import math
import string
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

translator = str.maketrans("", "", string.punctuation)

def tokenize(text):
    return text.lower().translate(translator).split()


def build_bm25_index(docs):
    doc_lengths = {}
    inverted_index = defaultdict(list)

    for doc_id, text in tqdm(docs.items(), desc="BM25 index"):
        tokens = tokenize(text)
        counts = Counter(tokens)
        doc_lengths[doc_id] = len(tokens)
        for term, tf in counts.items():
            inverted_index[term].append((doc_id, tf))

    n_docs = len(docs)
    avgdl = sum(doc_lengths.values()) / n_docs
    df = {term: len(postings) for term, postings in inverted_index.items()}
    return {"doc_lengths": doc_lengths, "inverted_index": inverted_index, "df": df, "n_docs": n_docs, "avgdl": avgdl}


def bm25_score_query(query_text, resources, k1=1.5, b=0.75):
    scores = defaultdict(float)
    n_docs = resources["n_docs"]
    avgdl = resources["avgdl"]

    for term in tokenize(query_text):
        if term not in resources["inverted_index"]:
            continue
        term_df = resources["df"][term]
        idf = math.log(1 + (n_docs - term_df + 0.5) / (term_df + 0.5))

        for doc_id, tf in resources["inverted_index"][term]:
            dl = resources["doc_lengths"][doc_id]
            denom = tf + k1 * (1 - b + b * dl / avgdl)
            scores[doc_id] += idf * (tf * (k1 + 1)) / denom

    return dict(scores)


def rank_scores(scores, top_k=None):
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return ranked if top_k is None else ranked[:top_k]


def dcg_at_k(rels, k=10):
    total = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        total += ((2 ** rel) - 1) / math.log2(i + 1)
    return total


def ndcg_at_k(ranked_docs, query_qrels, k=10):
    retrieved = [query_qrels.get(doc_id, 0) for doc_id, _ in ranked_docs[:k]]
    dcg = dcg_at_k(retrieved, k)
    ideal = sorted(query_qrels.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return 0.0 if idcg == 0 else dcg / idcg


def average_precision(ranked_docs, query_qrels):
    relevant = {doc_id for doc_id, rel in query_qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = 0
    precisions = []
    for rank, (doc_id, _) in enumerate(ranked_docs, start=1):
        if doc_id in relevant:
            hits += 1
            precisions.append(hits / rank)
    return float(np.mean(precisions)) if precisions else 0.0


def reciprocal_rank(ranked_docs, query_qrels):
    for rank, (doc_id, _) in enumerate(ranked_docs, start=1):
        if query_qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def evaluate_run(run, qrels, query_ids, k=10):
    rows = []
    for qid in query_ids:
        ranked = run.get(qid, [])
        rows.append({
            "qid": qid,
            "nDCG@10": ndcg_at_k(ranked, qrels.get(qid, {}), k),
            "AP": average_precision(ranked, qrels.get(qid, {})),
            "RR": reciprocal_rank(ranked, qrels.get(qid, {})),
        })
    per_query = pd.DataFrame(rows)
    summary = {
        "mean_nDCG@10": per_query["nDCG@10"].mean(),
        "MAP": per_query["AP"].mean(),
        "MRR": per_query["RR"].mean(),
    }
    return summary, per_query



def rrf_fusion(ranked_lists, k=60, top_k=100):
    scores = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return rank_scores(scores, top_k)
