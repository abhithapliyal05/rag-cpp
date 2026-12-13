# Fine-tuning the embedding model on FiQA

**Question:** does fine-tuning `bge-small-en-v1.5` on financial Q&A data improve retrieval?

**Answer: not with this setup.** None of three runs clearly beat the untrained model on
validation, and the best of them showed no significant difference on the held-out test
split. The RAG system keeps the original model.

## Results

nDCG@10, MRR@10 and Recall@10, searching all 57,638 passages.

### Validation (500 queries), used to compare runs

| Model | What changed | nDCG@10 | MRR@10 | Recall@10 |
|---|---|---|---|---|
| Untrained | | 0.4094 | 0.4880 | 0.4767 |
| Run 1 | one pass, temperature 0.05 (library default) | 0.4063 | 0.4854 | 0.4692 |
| Run 2 | temperature 0.01 | 0.4106 | 0.4912 | 0.4792 |
| Run 3 | run 2 plus hard negatives | 0.4103 | 0.4856 | 0.4816 |

### Test (648 queries), untrained against run 2

| Metric | Untrained | Run 2 | Difference | 95% interval | p |
|---|---|---|---|---|---|
| nDCG@10 | 0.4035 | 0.3999 | -0.0036 | -0.0139 to +0.0069 | 0.50 |
| MRR@10 | 0.4879 | 0.4747 | -0.0131 | -0.0299 to +0.0031 | 0.12 |
| Recall@10 | 0.4639 | 0.4704 | +0.0066 | -0.0086 to +0.0214 | 0.39 |

No difference is significant at the 0.05 level: every interval includes zero. That does
not prove the models are equal; an effect of about 0.01 could be too small for 648 queries
to detect.

The untrained test scores match the FiQA figures on the
[model card](https://huggingface.co/BAAI/bge-small-en-v1.5) (nDCG@10 40.34, MRR@10 48.78,
Recall@10 46.39), which is a check on the data loading, pooling and metrics.

## Setup

- **Data:** [BeIR/fiqa](https://huggingface.co/datasets/BeIR/fiqa), CC BY-SA 4.0, pinned by
  commit in `load_data.py`. Train 5,500 queries (14,166 pairs), validation 500, test 648.
  No query appears in two splits.
- **Empty passages:** 38 passages have no text. The 35 training pairs that point at them are
  dropped. Validation and test are left as published.
- **Model:** `BAAI/bge-small-en-v1.5`, CLS pooling, 384 dimensions, with the model card's
  query prefix on questions.
- **Training:** `MultipleNegativesRankingLoss`, one epoch, batch 32, learning rate 2e-5,
  10% warm-up, seed 42, texts cut to 256 tokens.
- **Hard negatives (run 3):** for each training question, one passage picked at random from
  positions 5 to 30 of the untrained model's unlabelled results. The top four are skipped
  because FiQA labels only a few answers per question, so they are often correct.
- **Scoring:** exact search over the whole corpus at 512 tokens, the same for every model.
- **Hardware:** laptop CPU (Intel Core Ultra 7 155H). Training took 72, 83 and 127 minutes
  for runs 1 to 3; scoring one model takes about 35 to 45 minutes.

## Method

Each run changed one thing. Runs were compared on validation only. The test split was used
for the untrained model and for run 2, chosen for its validation nDCG@10. The untrained
model was scored on test a second time, unchanged, to get per-query scores for the
significance test.

The significance test (`significance.py`) is paired: it compares the two models query by
query, with a bootstrap interval and a sign-flip randomisation test (10,000 samples each).

## Reproduce

Python 3.12, from this folder, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python load_data.py

# Untrained model
python evaluate.py --model BAAI/bge-small-en-v1.5 --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --out results/baseline.json

# Run 1
python train.py --max-seq-length 256
# Run 2
python train.py --max-seq-length 256 --temperature 0.01
# Run 3
python mine_negatives.py
python train.py --max-seq-length 256 --temperature 0.01 --hard-negatives runs/hard_negatives.json

# Score a tuned model on validation
python evaluate.py --model runs/bge-small-fiqa-1ep-256-t0.01 --validation-only --out results/tuned-1ep-256-t0.01.json

# Final test comparison
python evaluate.py --model BAAI/bge-small-en-v1.5 --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --test-only --out results/baseline-test-per-query.json
python evaluate.py --model runs/bge-small-fiqa-1ep-256-t0.01 --test-only --out results/final-test-run2.json
python significance.py results/baseline-test-per-query.json results/final-test-run2.json
```

Tuned weights are written to `runs/`, which is not committed. Run 1 was saved as
`runs/bge-small-fiqa-1ep-256`; the script now adds the temperature to the folder name.

## Limitations

- One epoch, one learning rate, one seed. Run-to-run variation from the seed was not measured.
- Training cut texts to 256 tokens; 31.6% of training passages are longer.
- Hard negatives were unlabelled passages, so some may have been correct answers.
- The significance test covers only the test comparison, not the validation runs.
- Why tuning did not help is untested. Candidates: the base model is already strong on this
  kind of text, the training was light, and FiQA labels are sparse.
- FiQA is financial Q&A. These results say nothing about the RAG system's own corpus of
  systems papers.
