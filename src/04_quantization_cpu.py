"""DistilBERT: reproduce FP32 vs dynamic INT8 (Linear) CPU inference.

Copy this file to <project>/src/04_quantization_cpu.py and execute from the
project root. Benchmark excludes model loading and tokenization; it includes
only forward pass on synthetic token IDs. It does NOT measure task accuracy.
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
RESULTS = Path(__file__).resolve().parents[1] / "results"


def make_inputs(length, vocab_size):
    gen = torch.Generator(device="cpu").manual_seed(42)
    ids = torch.randint(1000, vocab_size, (1, length), generator=gen)
    ids[0, 0] = 101
    ids[0, -1] = 102
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def storage_bytes(model):
    """Approx. raw tensor bytes in state_dict; not process RSS or file size."""
    seen = set()

    def visit(obj):
        if isinstance(obj, torch.Tensor):
            # Deduplicate shared storages when possible.
            try:
                storage = obj.untyped_storage()
                key = (storage.data_ptr(), storage.nbytes())
                if key in seen:
                    return 0
                seen.add(key)
                return storage.nbytes()
            except (RuntimeError, AttributeError):
                return obj.numel() * obj.element_size()
        if isinstance(obj, dict):
            return sum(visit(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(visit(v) for v in obj)
        return 0

    return visit(model.state_dict())


def benchmark(model, inputs, warmup, repeats):
    with torch.inference_mode():
        for _ in range(warmup):
            model(**inputs)
        timings = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(**inputs)
            timings.append(1000.0 * (time.perf_counter() - t0))
    timings_sorted = sorted(timings)
    p95_index = max(0, (95 * repeats + 99) // 100 - 1)
    return {
        "mean_ms": statistics.mean(timings),
        "median_ms": statistics.median(timings),
        "p95_ms": timings_sorted[p95_index],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 64, 128, 256])
    args = parser.parse_args()
    if args.threads < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("threads >= 1, warmup >= 0, repeats >= 1 are required")
    if any(x < 2 or x > 512 for x in args.lengths):
        parser.error("Sequence lengths must be in [2, 512]")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(f"PyTorch: {torch.__version__}; CPU threads: {args.threads}")
    print(f"Loading {MODEL_ID}")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to("cpu").float().eval()

    # Supported in PyTorch 2.14 but deprecated in favor of torchao.quantize_.
    # Kept here to give a straightforward, reproducible INT8 CPU baseline.
    try:
        from torch.ao.quantization import quantize_dynamic
        int8 = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False).eval()
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "This PyTorch installation lacks torch.ao.quantization.quantize_dynamic. "
            "Use a compatible version or migrate the experiment to torchao."
        ) from exc

    quantized_linears = sum(
        isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
        for module in int8.modules()
    )
    fp32_mb = storage_bytes(model) / (1024 ** 2)
    int8_mb = storage_bytes(int8) / (1024 ** 2)
    print(f"Quantized Linear modules: {quantized_linears}")
    print(f"Approx. state_dict tensor storage: FP32={fp32_mb:.2f} MiB; "
          f"dynamic INT8={int8_mb:.2f} MiB")
    if not quantized_linears:
        raise RuntimeError("No Linear modules were quantized; results would be invalid")

    rows = []
    with torch.inference_mode():
        for length in args.lengths:
            inputs = make_inputs(length, model.config.vocab_size)
            ref = model(**inputs).logits
            result = int8(**inputs).logits
            logit_delta = float((ref - result).abs().max().item())
            same_prediction = bool(torch.equal(ref.argmax(-1), result.argmax(-1)))

            fp32 = benchmark(model, inputs, args.warmup, args.repeats)
            qint8 = benchmark(int8, inputs, args.warmup, args.repeats)
            speedup = fp32["mean_ms"] / qint8["mean_ms"]
            print(
                f"L={length:>3} | FP32={fp32['mean_ms']:>8.2f} ms | "
                f"INT8={qint8['mean_ms']:>8.2f} ms | speedup={speedup:>5.2f}x | "
                f"same prediction={same_prediction}"
            )
            rows.append({
                "seq_length": length, "threads": args.threads, "batch_size": 1,
                "warmup": args.warmup, "repeats": args.repeats,
                "fp32_mean_ms": round(fp32["mean_ms"], 3),
                "fp32_median_ms": round(fp32["median_ms"], 3),
                "fp32_p95_ms": round(fp32["p95_ms"], 3),
                "int8_mean_ms": round(qint8["mean_ms"], 3),
                "int8_median_ms": round(qint8["median_ms"], 3),
                "int8_p95_ms": round(qint8["p95_ms"], 3),
                "mean_speedup_x": round(speedup, 3),
                "max_abs_logit_delta_synthetic": round(logit_delta, 6),
                "same_pred_synthetic": same_prediction,
                "fp32_tensor_storage_MiB": round(fp32_mb, 2),
                "int8_tensor_storage_MiB": round(int8_mb, 2),
                "quantized_linear_modules": quantized_linears,
            })

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"quantization_int8_cpu_{args.threads}threads.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / f"quantization_int8_cpu_{args.threads}threads_meta.json").write_text(
        json.dumps({
            "model": MODEL_ID, "pytorch": str(torch.__version__),
            "threads": args.threads, "warmup": args.warmup,
            "repeats": args.repeats,
            "method": "Dynamic INT8 quantization of torch.nn.Linear; CPU",
            "benchmark_scope": "model forward only; synthetic token IDs; no tokenizer",
            "quality_caveat": "Logit agreement on synthetic data is NOT accuracy on SST-2.",
        }, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saved:", path)
    print("NOTE: synthetic-logit agreement is NOT a measure of classification accuracy.")
    print("NOTE: quantization method uses a deprecated API for reproducibility;")
    print("      consider torchao for future production integrations.")


if __name__ == "__main__":
    main()
