"""CPU profiling: относительная стоимость операторов, не latency benchmark."""
import argparse
from pathlib import Path
import torch
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForSequenceClassification

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
OUT = Path(__file__).resolve().parents[1] / "results"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if not 2 <= args.length <= 512 or args.threads < 1:
        parser.error("length must be 2..512 and threads >=1")

    torch.set_num_threads(args.threads)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to("cpu").float().eval()
    generator = torch.Generator().manual_seed(42)
    ids = torch.randint(1000, model.config.vocab_size, (1, args.length), generator=generator)
    ids[0, 0], ids[0, -1] = 101, 102
    mask = torch.ones_like(ids)

    with torch.inference_mode():
        for _ in range(5):
            model(input_ids=ids, attention_mask=mask)
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True,
                     record_shapes=True) as prof:
            with record_function("distilbert_forward_cpu"):
                model(input_ids=ids, attention_mask=mask)
                
    OUT.mkdir(parents=True, exist_ok=True)
    report = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30)
    path = OUT / f"profile_cpu_L{args.length}_T{args.threads}.txt"
    path.write_text(report, encoding="utf-8")
    print(report)
    print("Saved:", path)
    print("Profiler adds overhead: do not use these times as the latency benchmark.")

if __name__ == "__main__":
    main()
