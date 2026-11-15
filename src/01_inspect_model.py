"""Первый запуск DistilBERT и проверка параметров, строго CPU."""
import platform
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

def main():
    torch.set_num_threads(4)
    print("OS:", platform.platform())
    print("PyTorch:", torch.__version__)
    print("CPU threads (PyTorch):", torch.get_num_threads())
    print("Loading:", MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model = model.to("cpu").float().eval()

    n_params = sum(p.numel() for p in model.parameters())
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    config = model.config
    print(f"Parameters: {n_params:,}")
    print(f"Weights memory: {n_bytes / 1024**2:.1f} MiB (FP32)")
    print(f"Layers: {config.n_layers}, heads: {config.n_heads}")
    print(f"Hidden dimension: {config.dim}, FFN dimension: {config.hidden_dim}")

    texts = [
        "I absolutely loved this movie!",
        "The service was terrible and the food was cold.",
    ]
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)

    for text, row in zip(texts, probs):
        label_id = int(row.argmax())
        print(f"Text: {text!r} -> {config.id2label[label_id]} "
              f"(p={float(row[label_id]):.3f})")
    print("Model device:", next(model.parameters()).device)

if __name__ == "__main__":
    main()
