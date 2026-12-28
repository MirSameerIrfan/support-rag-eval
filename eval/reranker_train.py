"""E10, step 2: score an open-source reranker, fine-tune it on Wix data, and score it again. Runs on the GPU machine.

    python reranker_train.py --data reranker --out out

Reads the files eval/reranker_data.py wrote. Loads the model's safetensors weights only, at a revision it records.
1. Scores the unmodified model: the held-out training questions, then the tuning questions.
2. Fine-tunes it: each step shows the model a question with its right piece and its hard negatives, and the loss
   (softmax cross-entropy over the group) rewards scoring the right piece highest.
3. After each pass over the data, checks the held-out questions, and keeps the pass that did best there.
4. Scores the tuning questions once with the kept model.

The tuning logs match eval/rerank.py's, so it scores them: --run-id rerank-bge-base_tune_1 or rerank-finetuned_tune_1.
Scores are the model's output through a sigmoid, between 0 and 1, like Google's ranker's.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class Reranker:
    def __init__(self, name, revision, max_length, device):
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, revision=revision, use_safetensors=True, num_labels=1
        ).to(device)
        self.max_length = max_length
        self.device = device

    def encode(self, queries, passages):
        return self.tokenizer(
            queries, passages, padding=True, truncation="only_second", max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

    @torch.no_grad()
    def score(self, query, passages, batch=64):
        """Sigmoid scores for one query and many passages, in the passages' order."""
        self.model.eval()
        scores = []
        for start in range(0, len(passages), batch):
            part = passages[start : start + batch]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = self.model(**self.encode([query] * len(part), part)).logits.view(-1)
            scores += torch.sigmoid(logits.float()).tolist()
        return scores


def held_out_check(reranker, groups):
    """How often the right piece scores above all its hard negatives, and the mean reciprocal rank."""
    first, reciprocal = 0, 0.0
    for group in groups:
        scores = reranker.score(group["query"], [group["positive"], *group["negatives"]])
        rank = 1 + sum(score > scores[0] for score in scores[1:])
        first += rank == 1
        reciprocal += 1 / rank
    return {"right piece first": round(first / len(groups), 4), "mean reciprocal rank": round(reciprocal / len(groups), 4)}


def score_tuning(reranker, rows, label, revision):
    out = []
    for row in rows:
        started = time.perf_counter()
        scores = reranker.score(row["query"], [record["text"] for record in row["records"]])
        out.append({
            "question_id": row["question_id"],
            "model": label,
            "revision": revision,
            "candidates": row["candidates"],
            "records": len(row["records"]),
            "queries": 0,
            "seconds": round(time.perf_counter() - started, 3),
            "scores": {record["id"]: score for record, score in zip(row["records"], scores, strict=True)},
        })
    return out


def train_one_pass(reranker, groups, optimizer, scheduler, scaler, args, log):
    reranker.model.train()
    order = random.sample(groups, len(groups))
    loss_fn = torch.nn.CrossEntropyLoss()
    steps = math.ceil(len(order) / args.batch_groups)
    optimizer.zero_grad()
    running, started = 0.0, time.perf_counter()
    for step in range(steps):
        batch = order[step * args.batch_groups : (step + 1) * args.batch_groups]
        queries, passages = [], []
        for group in batch:
            texts = [group["positive"], *group["negatives"][: args.negatives]]
            queries += [group["query"]] * len(texts)
            passages += texts
        size = 1 + args.negatives
        with torch.autocast("cuda", dtype=torch.float16):
            logits = reranker.model(**reranker.encode(queries, passages)).logits.view(len(batch), size)
            loss = loss_fn(logits.float(), torch.zeros(len(batch), dtype=torch.long, device=reranker.device))
        scaler.scale(loss / args.accumulate).backward()
        if (step + 1) % args.accumulate == 0 or step == steps - 1:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(reranker.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
        running += loss.item()
        if (step + 1) % 100 == 0:
            log(f"  step {step + 1}/{steps}: loss {running / 100:.4f}, {time.perf_counter() - started:.0f} s")
            running = 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="reranker")
    parser.add_argument("--out", default="out")
    parser.add_argument("--model", default="BAAI/bge-reranker-base")
    parser.add_argument("--negatives", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-groups", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=4)
    args = parser.parse_args()
    random.seed(10)
    torch.manual_seed(10)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": args.model, "settings": vars(args), "gpu": torch.cuda.get_device_name(0)}

    def log(message):
        print(message, flush=True)
        with (out / "log.txt").open("a", encoding="utf-8") as file:
            file.write(message + "\n")

    def save_summary():
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    revision = HfApi().model_info(args.model).sha
    summary["revision"] = revision
    log(f"{args.model} at {revision} on {summary['gpu']}")
    data = Path(args.data)
    train, held_out, tune = (read_jsonl(data / f"{name}.jsonl") for name in ("train", "held_out", "tune"))
    reranker = Reranker(args.model, revision, args.max_length, "cuda")

    started = time.perf_counter()
    summary["held out, unmodified"] = held_out_check(reranker, held_out)
    summary["held out, embedding search"] = {
        "right article first": round(sum(group["embedding_rank"] == 1 for group in held_out) / len(held_out), 4)
    }
    log(f"held out, unmodified: {summary['held out, unmodified']}; embedding: {summary['held out, embedding search']}")
    write_jsonl(out / "rerank-bge-base_tune_1.jsonl", score_tuning(reranker, tune, args.model, revision))
    summary["seconds scoring, unmodified"] = round(time.perf_counter() - started)
    save_summary()
    log(f"unmodified model scored in {summary['seconds scoring, unmodified']} s")

    optimizer = torch.optim.AdamW(reranker.model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    updates = math.ceil(math.ceil(len(train) / args.batch_groups) / args.accumulate) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * updates), updates)
    scaler = torch.amp.GradScaler("cuda")
    best = None
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train_one_pass(reranker, train, optimizer, scheduler, scaler, args, log)
        check = held_out_check(reranker, held_out)
        summary[f"held out, after pass {epoch}"] = check
        summary[f"seconds training pass {epoch}"] = round(time.perf_counter() - started)
        log(f"pass {epoch}: {check}, {summary[f'seconds training pass {epoch}']} s")
        if best is None or check["mean reciprocal rank"] > best[1]:
            best = (epoch, check["mean reciprocal rank"])
            reranker.model.save_pretrained(out / "kept", safe_serialization=True)
            reranker.tokenizer.save_pretrained(out / "kept")
        save_summary()

    summary["kept pass"] = best[0]
    reranker = Reranker(str(out / "kept"), None, args.max_length, "cuda")
    started = time.perf_counter()
    write_jsonl(out / "rerank-finetuned_tune_1.jsonl",
                score_tuning(reranker, tune, f"{args.model} fine-tuned, pass {best[0]}", revision))
    summary["seconds scoring, fine-tuned"] = round(time.perf_counter() - started)
    save_summary()
    log(f"done: kept pass {best[0]}")


if __name__ == "__main__":
    main()
