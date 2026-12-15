"""Fine-tune bge-small on the FiQA training split.

    python train.py --trial 20     # time a few steps, save nothing
    python train.py --epochs 1     # full run, saves the tuned model
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import BatchSamplers
from transformers import TrainerCallback, set_seed

from evaluate import QUERY_PREFIX, load_fiqa

BASE_MODEL = "BAAI/bge-small-en-v1.5"
BASE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
WARMUP_SHARE = 0.1
OUTPUT_DIR = Path(__file__).parent / "runs"


def training_pairs(negatives_file=None):
    """(query, correct passage) pairs from the train split only, empty passages dropped.

    With negatives_file, each pair also gets one wrong passage that looks right.
    """
    passages, questions, splits = load_fiqa()
    negatives = json.loads(Path(negatives_file).read_text(encoding="utf-8")) if negatives_file else None
    pick = random.Random(SEED)
    rows = []
    for qid, relevant in splits["train"].items():
        for pid in sorted(relevant):
            if not passages[pid]:
                continue
            row = {"query": questions[qid], "positive": passages[pid]}
            if negatives:
                row["negative"] = passages[pick.choice(negatives[qid])]
            rows.append(row)
    return Dataset.from_list(rows)


class StepTimer(TrainerCallback):
    """Records when each optimiser step ends, to measure speed."""

    def __init__(self):
        self.ends = []

    def on_step_end(self, args, state, control, **kwargs):
        self.ends.append(time.time())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--trial", type=int, default=0, help="stop after this many steps and report speed")
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    # The library default is 0.05; the bge model card says it was trained with 0.01.
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--hard-negatives", help="file written by mine_negatives.py")
    args = parser.parse_args()
    name = f"bge-small-fiqa-{args.epochs}ep-{args.max_seq_length}-t{args.temperature}"
    if args.hard_negatives:
        name += "-hn"

    set_seed(SEED)
    pairs = training_pairs(args.hard_negatives)
    steps_per_epoch = math.ceil(len(pairs) / BATCH_SIZE)
    total_steps = args.trial or steps_per_epoch * args.epochs
    print(f"training pairs: {len(pairs)}, steps per epoch: about {steps_per_epoch}", flush=True)

    model = SentenceTransformer(BASE_MODEL, revision=BASE_REVISION, device="cpu")
    model.max_seq_length = args.max_seq_length

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(OUTPUT_DIR / f"{name}-checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.trial or -1,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=int(total_steps * WARMUP_SHARE),
        # The model card's query prefix, on questions only; same as in evaluation.
        prompts={"query": QUERY_PREFIX},
        # Never put the same text twice in a batch: it would be treated as a wrong answer.
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=SEED,
        data_seed=SEED,
        use_cpu=True,
        # Keep one recent checkpoint so a crash does not lose the whole run.
        save_strategy="no" if args.trial else "steps",
        save_steps=100,
        save_total_limit=1,
        logging_steps=1 if args.trial else 20,
        report_to="none",
    )

    timer = StepTimer()
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=pairs,
        # For each question, its passage is the right answer and the other
        # passages in the batch are the wrong ones.
        loss=MultipleNegativesRankingLoss(model, scale=1 / args.temperature),
        callbacks=[timer],
    )
    trainer.train(resume_from_checkpoint=args.resume or None)

    if args.trial:
        # The first steps include one-off warm-up costs, so leave them out.
        warm = timer.ends[2:] if len(timer.ends) > 3 else timer.ends
        seconds = (warm[-1] - warm[0]) / (len(warm) - 1)
        print(f"max_seq_length {args.max_seq_length}: {seconds:.1f} s per step, "
              f"about {seconds * steps_per_epoch / 60:.0f} min per epoch")
    else:
        final = OUTPUT_DIR / name
        model.save_pretrained(str(final))
        print(f"saved tuned model to {final}")


if __name__ == "__main__":
    main()
