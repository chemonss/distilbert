"""Измерение latency отдельных CPU forward-pass без токенизации/профайлера.

Синтетические токены: корректная форма и маска, НЕ проверка качества.
"""
import argparse
import json
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def make_inputs(length, vocab_size):
    # Все позиции активны: модель действительно обрабатывает длину L.
    generator = torch.Generator(device="cpu").manual_seed(42)
    ids = torch.randint(1000, vocab_size, (1, length), generator=generator)
    ids[0, 0] = 101  # [CLS]
    ids[0, -1] = 102  # [SEP]
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 64, 128, 256])
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("Check arguments: threads>=1, repeats>=1, warmup>=0")
    if any(L < 2 or L > 512 for L in args.lengths):
        parser.error("Length must be within 2..512")

    torch.set_num_threads(args.threads)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model = model.to("cpu").float().eval()
    vocab_size = model.config.vocab_size
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    with torch.inference_mode():
        for L in args.lengths:
            inputs = make_inputs(L, vocab_size)
            for _ in range(args.warmup):
                _ = model(**inputs).logits
            timings = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                _ = model(**inputs).logits
                timings.append((time.perf_counter() - start) * 1000.0)
            avg = statistics.mean(timings)
            med = statistics.median(timings)
            p95 = sorted(timings)[max(0, int(0.95 * len(timings) + 0.999999) - 1)]
            row = {
                "model": MODEL_ID,
                "device": "cpu",
                "precision": "fp32",
                "batch_size": 1,
                "threads": args.threads,
                "seq_length": L,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "latency_mean_ms": round(avg, 3),
                "latency_median_ms": round(med, 3),
                "latency_p95_ms": round(p95, 3),
                "estimated_fps_from_mean": round(1000.0 / avg, 2),
            }
            rows.append(row)
            print(f"L={L:>3} | mean={avg:>8.2f} ms | median={med:>8.2f} ms | "
                  f"p95={p95:>8.2f} ms | approx FPS={1000.0 / avg:.1f}")

    import csv
    output = RESULTS_DIR / f"baseline_cpu_{args.threads}threads.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    info = {
        "timestamp_local": datetime.now().astimezone().isoformat(),
        "model": MODEL_ID,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": args.threads,
        "benchmark_method": "CPU inference_mode, FP32, synthetic input IDs, no tokenization",
    }
    (RESULTS_DIR / f"environment_{args.threads}threads.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saved:", output)

if __name__ == "__main__":
    main()
