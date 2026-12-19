import argparse
import math
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from ..backbone import encode, load_backbone, trainable_state
from .data import dataset
from .model import S1MatPred


def train(
    model,
    tokenizer,
    rows,
    output,
    *,
    epochs=25,
    batch_size=4,
    accumulation=4,
    max_length=768,
    head_lr=5e-4,
    backbone_lr=5e-5,
    warmup=0.03,
    drop_last=False,
):
    if not rows or min(epochs, batch_size, accumulation, max_length) < 1 or not 0 <= warmup < 1:
        raise ValueError("Invalid training settings")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    device = model.attn_query.device
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    train_loader = DataLoader(rows, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    tuned = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = AdamW(
        [
            dict(params=[model.attn_query, *model.head.parameters()], lr=head_lr, weight_decay=0.0),
            dict(params=tuned, lr=backbone_lr, weight_decay=0.01),
        ]
    )
    batches = len(train_loader)
    if drop_last:
        batches -= batches % accumulation
    if not batches:
        raise ValueError("No complete optimizer batch")
    steps = math.ceil(batches / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * warmup), steps)
    updates = 0
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    trainable = [p for p in model.parameters() if p.requires_grad]

    def tokenize(texts):
        return encode(tokenizer, list(texts), device, max_length)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for i, (texts, targets) in enumerate(train_loader):
            if i >= batches:
                break
            start = (i // accumulation) * accumulation * batch_size
            size = min(len(rows) - start, accumulation * batch_size)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                loss = model(**tokenize(texts), labels=targets)["loss"]
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss * (len(targets) / size)).backward()
            if (i + 1) % accumulation and i + 1 < batches:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=not mixed)
            prior = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prior:
                scheduler.step()
                updates += 1
            optimizer.zero_grad(set_to_none=True)
    torch.save(
        dict(
            settings=model.settings,
            max_length=max_length,
            state=trainable_state(model),
            epochs=epochs,
            steps=updates,
        ),
        output / "final.pt",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("task", choices=["eta", "rank"])
    parser.add_argument("train_file")
    parser.add_argument("output")
    parser.add_argument("--holdout")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--drop-last", action="store_true")
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--widths", type=int, nargs="+", default=[2048, 2048, 1024])
    parser.add_argument("--unfrozen", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rows = dataset(args.train_file, args.task, args.holdout)
    base, tok = load_backbone(args.model, args.device, args.trust_remote_code)
    model = S1MatPred(base, args.task, widths=args.widths, unfrozen=args.unfrozen)
    del base
    train(
        model.to(args.device),
        tok,
        rows,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accumulation=args.accumulation,
        drop_last=args.drop_last,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
