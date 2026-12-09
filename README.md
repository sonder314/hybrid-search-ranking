# Hybrid Search and Learning to Rank

A two-stage search experiment on medical literature. On 323 NFCorpus queries, combining dense and learned sparse scores reached **0.3614 mean nDCG@10**, compared with **0.2939** for BM25. The best linear learned ranker reached 0.3520. This is an offline study of candidate retrieval and relevance ranking, two components also used in recommendation systems.

![nDCG at 10 across dense fusion weights](results/alpha_sweep.png)

## Experiment

The BEIR NFCorpus test split supplies 3,633 documents, queries and graded relevance judgments. BM25 indexes lowercased titles and bodies after punctuation removal. A MiniLM bi-encoder retrieves by cosine similarity. Reciprocal rank fusion of their top lists selects 100 candidates per query for the expensive scorers.

| Component | Implementation |
|---|---|
| Dense | L2-normalized embeddings from `sentence-transformers/all-MiniLM-L6-v2` |
| Learned sparse | `naver/splade-cocondenser-ensembledistil` with log-ReLU weights, top 512 positive dimensions and sparse dot products |
| Late interaction | `colbert-ir/colbertv2.0` backbone, normalized final hidden states and query-token MaxSim. This is a simplified implementation without the official ColBERT projection and indexing pipeline |
| Score fusion | Union of returned candidates, per-query normalization and a sweep over five dense weights. The winning weight was 0.25 |
| Learning to rank | Query-normalized retrieval scores and document length feed a linear pairwise ranker. RankNet uses pairwise logistic loss. The LambdaRank variant weights pairs by an approximate change in discounted gain. Training uses five folds grouped by query |

## Recorded results

| System | Mean nDCG@10 | MRR in the returned list |
|---|---:|---:|
| BM25 | 0.2939 | 0.5047 |
| Dense | 0.3166 | 0.5101 |
| Token-level MaxSim | 0.3290 | 0.5386 |
| SPLADE | 0.3528 | 0.5821 |
| RankNet | 0.3520 | 0.5632 |
| LambdaRank variant | 0.3454 | 0.5578 |
| Dense + SPLADE | **0.3614** | **0.5869** |

The paired mean difference against BM25 was 0.067516 nDCG@10 (descriptive 95% interval 0.047411–0.087621). Dropping SPLADE hurt the LambdaRank variant most. [All 11 comparisons](results/comparison.csv) · [Feature ablation](results/feature_ablation.png) · [Per-query distributions](results/per_query_distribution.png)

**Interpretation.** Alpha and the winning system were selected on the same query set used to report the improvement. The LTR predictions are out-of-fold by query, within the supplied test query set. The interval does not account for model selection. Expensive scorers inherit the first-stage candidate pool. The original notebook's “MAP” averages precision only at *retrieved* relevant hits. Missed relevant documents do not enter its denominator. The archived CSV calls it `mean_hit_normalized_ap`; use nDCG@10 for standard comparisons. Lambda weighting uses IDCG@10 and discounts even for positions beyond ten.

## Run

From the repository root in an isolated Python environment:

```bash
python -m pip install -r requirements.txt
python smoke.py
```

The smoke check uses three synthetic documents and exercises BM25, reciprocal rank fusion and the metric definitions. To repeat the full experiment, obtain the BEIR-format NFCorpus data under the applicable terms. Place `corpus.jsonl`, `queries.jsonl` and `qrels/test.tsv` under `data/nfcorpus/`. Run `jupyter lab experiment.ipynb` and execute the cells in order. The three pretrained model identifiers must be available locally or downloadable. Full-corpus encoding and token-level reranking can take substantial time and memory. New figures are written to `runs/`. The recorded figures stay in `results/`.

## Origin and scope

Curated from the completed DLS Assignment 2 experiment. The comparison table was exported from the printed final table in original cell 17 (one-based, including Markdown). Figures preserve the original plotted values. The portfolio version extracts reusable ranking functions, reads the standard BEIR files locally and separates run outputs. Exact model revisions were not recorded. No corpus, judgments or pretrained weights are distributed here. Dataset citation: Boteva et al., *A Full-Text Learning to Rank Dataset for Medical Information Retrieval*, ECIR 2016. [NFCorpus and usage terms](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/)
