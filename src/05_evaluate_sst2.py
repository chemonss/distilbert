r"""Evaluate FP32 vs dynamic INT8 DistilBERT on all 872 labeled SST-2 validation texts.

Usage (from project root):
    .\.venv\Scripts\python.exe -m pip install datasets
    .\.venv\Scripts\python.exe src\05_evaluate_sst2.py

This is a TASK-QUALITY comparison, not a latency benchmark.
"""
import csv
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
RESULTS = Path(__file__).resolve().parents[1] / "results"
BATCH_SIZE = 16
MAX_LENGTH = 128


def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    fp32 = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).cpu().float().eval()
    from torch.ao.quantization import quantize_dynamic
    int8 = quantize_dynamic(fp32, {torch.nn.Linear}, dtype=torch.qint8, inplace=False).eval()

    # Use the labeled validation split, not SST-2's label-hidden test split.
    examples = load_dataset("stanfordnlp/sst2", split="validation")
    original = []
    quantized = []
    labels = []
    changed = []
    n = len(examples)
    with torch.inference_mode():
        for start in range(0, n, BATCH_SIZE):
            batch = examples.select(range(start, min(start + BATCH_SIZE, n)))
            tokenized = tokenizer(
                list(batch["sentence"]), padding=True, truncation=True,
                max_length=MAX_LENGTH, return_tensors="pt"
            )
            p_fp32 = fp32(**tokenized).logits.argmax(dim=-1).tolist()
            p_int8 = int8(**tokenized).logits.argmax(dim=-1).tolist()
            original.extend(p_fp32)
            quantized.extend(p_int8)
            labels.extend(batch["label"])
            for i, (a, b) in enumerate(zip(p_fp32, p_int8)):
                if a != b:
                    changed.append({
                        "idx": int(batch["idx"][i]),
                        "sentence": batch["sentence"][i],
                        "label": int(batch["label"][i]),
                        "fp32_prediction": int(a),
                        "int8_prediction": int(b),
                    })
            print(f"Evaluated {len(labels)}/{n}", end="\r", flush=True)

    fp32_correct = sum(a == y for a, y in zip(original, labels))
    int8_correct = sum(a == y for a, y in zip(quantized, labels))
    fp32_better = sum((a == y) and (b != y) for a, b, y in zip(original, quantized, labels))
    int8_better = sum((a != y) and (b == y) for a, b, y in zip(original, quantized, labels))
    report = {
        "model": MODEL_ID, "dataset": "stanfordnlp/sst2", "split": "validation",
        "samples": n, "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH,
        "cpu_threads": 8, "quantization": "dynamic INT8 Linear",
        "fp32_correct": fp32_correct, "int8_correct": int8_correct,
        "fp32_accuracy": round(fp32_correct / n, 6),
        "int8_accuracy": round(int8_correct / n, 6),
        "accuracy_delta_percentage_points": round(100 * (int8_correct - fp32_correct) / n, 4),
        "disagreements": len(changed),
        "fp32_correct_int8_wrong": fp32_better,
        "fp32_wrong_int8_correct": int8_better,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "sst2_fp32_int8_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (RESULTS / "sst2_changed_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["idx", "sentence", "label", "fp32_prediction", "int8_prediction"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(changed)
    print(" " * 40, end="\r")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Saved: results/sst2_fp32_int8_quality.json")
    print("Saved: results/sst2_changed_predictions.csv")


if __name__ == "__main__":
    main()
