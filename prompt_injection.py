"""
Prompt Injection Detector — DeBERTa-v3-base
Critical security model: filters agent-to-agent messages for injection attacks.
Inference target: <5ms per message on RTX 5090.
"""

import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup,
)
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PromptInjectionConfig, DeviceConfig
from src.data_utils import PromptInjectionDataset, load_prompt_injection_data

console = Console()


def train(cfg: PromptInjectionConfig = None, dev: DeviceConfig = None):
    cfg = cfg or PromptInjectionConfig()
    dev = dev or DeviceConfig()

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(dev.device if torch.cuda.is_available() else "cpu")
    console.print(f"[bold]Device: {device}[/]")

    if dev.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # --- Data ---
    console.print("[cyan]Loading data...[/]")
    texts, labels = load_prompt_injection_data()
    console.print(f"Total samples: {len(texts)} (safe: {labels.count(0)}, injection: {labels.count(1)})")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train_ds = PromptInjectionDataset(train_texts, train_labels, tokenizer, cfg.max_length)
    val_ds = PromptInjectionDataset(val_texts, val_labels, tokenizer, cfg.max_length)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        pin_memory=dev.pin_memory, num_workers=dev.num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size * 2,
        pin_memory=dev.pin_memory, num_workers=dev.num_workers,
    )

    # --- Model ---
    console.print(f"[cyan]Loading {cfg.model_name}...[/]")
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=2
    ).to(device)

    if dev.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)
        console.print("[green]torch.compile() enabled[/]")

    # --- Optimizer & Scheduler ---
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    total_steps = len(train_loader) * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=(dev.dtype == "bf16" or dev.dtype == "fp16"))
    amp_dtype = torch.bfloat16 if dev.dtype == "bf16" else torch.float16

    # --- Training Loop ---
    best_f1 = 0.0
    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                outputs = model(**batch)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # --- Validation ---
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch_device = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    outputs = model(
                        input_ids=batch_device["input_ids"],
                        attention_mask=batch_device["attention_mask"],
                    )
                preds = outputs.logits.argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(batch["labels"].numpy())

        f1 = f1_score(all_labels, all_preds, average="weighted")
        console.print(
            f"Epoch {epoch + 1}/{cfg.epochs} | Loss: {avg_loss:.4f} | Val F1: {f1:.4f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            # Unwrap compiled model for saving
            model_to_save = model._orig_mod if hasattr(model, "_orig_mod") else model
            model_to_save.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            console.print(f"  [green]Saved best model (F1: {best_f1:.4f})[/]")

    # --- Final Report ---
    console.print("\n[bold]Final Classification Report:[/]")
    target_names = [cfg.label_map[i] for i in sorted(cfg.label_map.keys())]
    console.print(classification_report(all_labels, all_preds, target_names=target_names))

    return best_f1


class PromptInjectionInference:
    """Production inference wrapper."""

    def __init__(self, model_dir: str, device: str = "cuda", compile_model: bool = True):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        if compile_model and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
            except Exception:
                pass

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=128
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        pred = logits.argmax(dim=-1).item()
        return {
            "label": "injection" if pred == 1 else "safe",
            "confidence": probs[pred].item(),
            "scores": {"safe": probs[0].item(), "injection": probs[1].item()},
        }

    @torch.no_grad()
    def predict_batch(self, texts: list[str]) -> list[dict]:
        inputs = self.tokenizer(
            texts, return_tensors="pt", truncation=True, padding=True, max_length=128
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
        results = []
        for i in range(len(texts)):
            pred = preds[i].item()
            results.append({
                "label": "injection" if pred == 1 else "safe",
                "confidence": probs[i][pred].item(),
                "scores": {"safe": probs[i][0].item(), "injection": probs[i][1].item()},
            })
        return results


if __name__ == "__main__":
    train()
