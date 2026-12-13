"""Score an embedding model on BeIR/fiqa, searching the whole corpus.

The same script scores the untrained model and, later, the fine-tuned one,
so "before" and "after" differ only in the model weights.

    python evaluate.py --model BAAI/bge-small-en-v1.5 --revision <sha> --out results/baseline.json
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from load_data import DATA_REPO, QRELS_REPO, REVISIONS

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
K = 10


def load_fiqa():
    corpus = load_dataset(DATA_REPO, "corpus", split="corpus", revision=REVISIONS[DATA_REPO])
    queries = load_dataset(DATA_REPO, "queries", split="queries", revision=REVISIONS[DATA_REPO])
    qrels = load_dataset(QRELS_REPO, revision=REVISIONS[QRELS_REPO])

    passages = {str(r["_id"]): f"{r['title']} {r['text']}".strip() for r in corpus}
    questions = {str(r["_id"]): r["text"] for r in queries}

    splits = {}
    for name, rows in qrels.items():
        relevant = {}
        for r in rows:
            if r["score"] > 0:
                relevant.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
        splits[name] = relevant
    return passages, questions, splits


def metrics(ranked, relevant):
    """nDCG@K, MRR@K and Recall@K for one query, with yes/no relevance.

    ranked: passage ids, best first. relevant: set of correct passage ids.
    """
    hits = [pid in relevant for pid in ranked[:K]]
    dcg = sum(1 / math.log2(i + 2) for i, hit in enumerate(hits) if hit)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), K)))
    first = next((i for i, hit in enumerate(hits) if hit), None)
    return {
        f"ndcg@{K}": dcg / ideal,
        f"mrr@{K}": 0.0 if first is None else 1 / (first + 1),
        f"recall@{K}": sum(hits) / len(relevant),
    }


def encode(model, texts, **kwargs):
    # Unit-length vectors, so a dot product is the cosine similarity.
    return model.encode(texts, normalize_embeddings=True, convert_to_tensor=True, batch_size=64, **kwargs)


def score(model, passage_ids, passage_vectors, questions, relevant, prefix):
    qids = list(relevant)
    query_vectors = encode(model, [prefix + questions[q] for q in qids])
    # Exact search over every passage: no approximate index to blur the comparison.
    top = torch.topk(query_vectors @ passage_vectors.T, K, dim=1).indices.tolist()
    per_query = [metrics([passage_ids[i] for i in row], relevant[q]) for q, row in zip(qids, top)]
    result = {name: sum(m[name] for m in per_query) / len(per_query) for name in per_query[0]}
    result["queries"] = len(qids)
    result["per_query"] = dict(zip(qids, per_query))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--validation-only", action="store_true", help="leave the test split untouched")
    parser.add_argument("--test-only", action="store_true", help="final score for the one chosen model")
    args = parser.parse_args()

    torch.manual_seed(42)
    model = SentenceTransformer(args.model, revision=args.revision, device="cpu")
    # Always score at 512 tokens, whatever length the model was trained at.
    model.max_seq_length = 512
    pooling = model[1].get_config_dict()
    print(f"pooling: {pooling}, max tokens: {model.max_seq_length}", flush=True)

    passages, questions, splits = load_fiqa()
    passage_ids = list(passages)
    started = time.time()
    passage_vectors = encode(model, [passages[p] for p in passage_ids], show_progress_bar=True)
    minutes = (time.time() - started) / 60
    print(f"embedded {len(passage_ids)} passages in {minutes:.1f} min", flush=True)

    # The prefix is fixed in advance from the model card. The no-prefix run is only
    # for comparison with the current RAG system, and only on validation.
    runs = [("validation", QUERY_PREFIX), ("test", QUERY_PREFIX), ("validation", "")]
    if args.validation_only:
        runs = [("validation", QUERY_PREFIX)]
    if args.test_only:
        runs = [("test", QUERY_PREFIX)]
    results = []
    for split, prefix in runs:
        row = {"split": split, "query_prefix": bool(prefix)}
        row.update(score(model, passage_ids, passage_vectors, questions, splits[split], prefix))
        print({k: v for k, v in row.items() if k != "per_query"}, flush=True)
        results.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "model_revision": args.revision,
        "dataset_revisions": REVISIONS,
        "passages": len(passage_ids),
        "results": results,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
