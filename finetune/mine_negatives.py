"""Find hard negatives for the training questions using the untrained model.

A hard negative is a passage that looks relevant to the model but is not
labelled as an answer. Only train-split questions are used.

    python mine_negatives.py
"""

import json
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from evaluate import QUERY_PREFIX, encode, load_fiqa
from train import BASE_MODEL, BASE_REVISION

# FiQA labels only a few answers per question, so the very top unlabelled
# passages are often correct too. Skip those and take the ones just below.
SKIP = 4
UNTIL = 30
OUTPUT = Path(__file__).parent / "runs" / "hard_negatives.json"


def main():
    model = SentenceTransformer(BASE_MODEL, revision=BASE_REVISION, device="cpu")
    model.max_seq_length = 512
    passages, questions, splits = load_fiqa()

    passage_ids = [p for p in passages if passages[p]]
    vectors = encode(model, [passages[p] for p in passage_ids], show_progress_bar=True)

    relevant = splits["train"]
    qids = list(relevant)
    query_vectors = encode(model, [QUERY_PREFIX + questions[q] for q in qids])
    deepest = UNTIL + max(len(r) for r in relevant.values())
    top = torch.topk(query_vectors @ vectors.T, deepest, dim=1).indices.tolist()

    negatives = {}
    for qid, row in zip(qids, top):
        unlabelled = [passage_ids[i] for i in row if passage_ids[i] not in relevant[qid]]
        negatives[qid] = unlabelled[SKIP:UNTIL]

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(negatives), encoding="utf-8")
    print(f"saved negatives for {len(negatives)} questions to {OUTPUT}")


if __name__ == "__main__":
    main()
