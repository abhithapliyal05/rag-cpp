"""Load BeIR/fiqa from Hugging Face and print what is actually in it.

Run this before any training: it confirms the split sizes, the licence the
dataset card declares, and that the splits do not share queries (a shared
query would leak test data into training and inflate the final score).
"""

from datasets import load_dataset
from huggingface_hub import HfApi

DATA_REPO = "BeIR/fiqa"
QRELS_REPO = "BeIR/fiqa-qrels"
# Pinned dataset commits, so every later score is computed on identical data.
REVISIONS = {
    DATA_REPO: "979c07a7cb5ccc6ca009792241fa1250b98055dd",
    QRELS_REPO: "252958f2d646e22cab6d0c72dd3f0d5de6d0655a",
}


def main():
    api = HfApi()
    for repo in (DATA_REPO, QRELS_REPO):
        info = api.dataset_info(repo, revision=REVISIONS[repo])
        licence = info.card_data.get("license") if info.card_data else None
        print(f"{repo}: revision {info.sha}, licence on card: {licence}")

    corpus = load_dataset(DATA_REPO, "corpus", split="corpus", revision=REVISIONS[DATA_REPO])
    queries = load_dataset(DATA_REPO, "queries", split="queries", revision=REVISIONS[DATA_REPO])
    qrels = load_dataset(QRELS_REPO, revision=REVISIONS[QRELS_REPO])

    corpus_ids = {str(i) for i in corpus["_id"]}
    query_ids = {str(i) for i in queries["_id"]}
    print(f"\ncorpus passages: {len(corpus)}")
    print(f"queries (all splits together): {len(queries)}")
    empty_ids = {str(i) for i, text in zip(corpus["_id"], corpus["text"]) if not text.strip()}
    print(f"passages with empty text: {len(empty_ids)}")

    split_queries = {}
    print("\nsplit        query-passage pairs   queries   pairs per query   scores   missing ids")
    for name, split in qrels.items():
        qids = [str(i) for i in split["query-id"]]
        cids = [str(i) for i in split["corpus-id"]]
        split_queries[name] = set(qids)
        missing = sum(q not in query_ids for q in qids) + sum(c not in corpus_ids for c in cids)
        pairs_on_empty = sum(c in empty_ids for c in cids)
        if pairs_on_empty:
            print(f"warning: {name} has {pairs_on_empty} pairs pointing at an empty passage")
        print(
            f"{name:<12} {len(split):>19}   {len(set(qids)):>7}   "
            f"{len(split) / len(set(qids)):>15.2f}   {sorted(set(split['score']))}   {missing:>11}"
        )

    print()
    names = list(split_queries)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            print(f"queries shared by {a} and {b}: {len(split_queries[a] & split_queries[b])}")


if __name__ == "__main__":
    main()
