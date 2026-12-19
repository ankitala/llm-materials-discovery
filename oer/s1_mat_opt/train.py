import argparse
import json
import math
import random
from pathlib import Path

import torch

from ..backbone import load_backbone, restore, trainable_state
from ..runtime import read_rows, resolve
from .actions import canonical, composition
from .grpo import sample, update
from .lora import attach
from .rewards import batch_values, score_group


def read_states(path):
    if Path(path).suffix.lower() != ".xlsx":
        return read_rows(path)
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book.active.values)
        header = next(rows)
        return [
            dict(zip(header, row, strict=True)) for row in rows if any(v is not None for v in row)
        ]
    finally:
        book.close()


def render(tokenizer, instruction, row, formula, initial, current):
    eta = row.get("eta_mV")
    if eta is None:
        eta = initial
    state = dict(Material=formula, j_mA_cm2=current, eta_mV=float(eta))
    for k in ("Structure_type", "Support", "Morphology"):
        if row.get(k):
            state[k] = row[k]
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(state, ensure_ascii=False, allow_nan=False)},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def train(
    model,
    tokenizer,
    states,
    instruction,
    values,
    preferences,
    output,
    *,
    epochs=50,
    max_steps=50000,
    save_every=2000,
    group_size=6,
    max_tokens=128,
    lr=1e-6,
    beta=0.05,
    seed=42,
    resume=None,
):
    if (
        not states
        or not instruction.strip()
        or group_size < 2
        or min(epochs, max_steps, save_every, max_tokens) < 1
        or not 0 < lr < math.inf
        or not 0 <= beta < math.inf
    ):
        raise ValueError("Invalid training settings")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    step = 0
    torch.manual_seed(seed)
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        restore(model, state["adapters"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        if state["size"] != len(states) or state["seed"] != seed:
            raise ValueError("Incompatible checkpoint")
        torch.set_rng_state(state["rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state

    def save(path):
        temp = path.with_suffix(".tmp")
        torch.save(
            dict(
                adapters=trainable_state(model),
                optimizer=optimizer.state_dict(),
                step=step,
                size=len(states),
                seed=seed,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            ),
            temp,
        )
        temp.replace(path)

    for epoch in range(step // len(states), epochs):
        indices = list(range(len(states)))
        random.Random(seed + epoch).shuffle(indices)
        for idx in indices[step % len(states) :]:
            if step >= max_steps:
                break
            row = states[idx]
            formula = row.get("formula") or row["Material"]
            canonical(composition(formula))
            current = float(row.get("j_mA_cm2", 100))
            if not 0 < current < math.inf:
                raise ValueError("Invalid current density")
            with torch.no_grad():
                (initial,) = batch_values(values([formula], current), 1)
                prompt = render(tokenizer, instruction, row, formula, initial, current)
                rollout = sample(model, tokenizer, prompt, group_size, max_tokens)
                rewards = score_group(formula, initial, rollout.texts, current, values, preferences)
            update(model, optimizer, rollout, rewards, beta)
            step += 1
            if step % save_every == 0:
                save(output / f"step-{step}.pt")
        if step >= max_steps:
            break
    save(output / "final.pt")
    return step


def load_evaluator(spec, device, *, backbone=None, task=None, trust_remote_code=False):
    if backbone is not None:
        from ..s1_mat_pred.inference import Predictor

        predictor = Predictor(backbone, spec, device, trust_remote_code)
        if predictor.model.task != task:
            raise ValueError("Unexpected prediction task")

        def evaluate(items, current):
            def material(formula):
                return dict(Material=formula, Reaction="OER", j_mA_cm2=current)

            if task == "eta":
                rows = [material(formula) for formula in items]
                return [r["eta_mV"] for r in predictor(rows)]
            rows = [dict(A=material(a), B=material(b), j_mA_cm2=current) for a, b in items]
            return [r["probability_B"] for r in predictor(rows)]

        return evaluate
    if Path(spec).is_file():
        evaluator = torch.jit.load(spec, map_location=device).eval()
        for weight in evaluator.parameters():
            weight.requires_grad_(False)
        return evaluator
    return resolve(spec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("states")
    parser.add_argument("output")
    parser.add_argument("--instruction", type=Path, required=True)
    parser.add_argument("--pred-backbone")
    parser.add_argument("--values", required=True)
    parser.add_argument("--preferences", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    options = dict(backbone=args.pred_backbone, trust_remote_code=args.trust_remote_code)
    values = load_evaluator(args.values, args.device, task="eta", **options)
    preferences = load_evaluator(args.preferences, args.device, task="rank", **options)
    model, tokenizer = load_backbone(args.model, args.device, args.trust_remote_code)
    actor = attach(model.to(args.device))
    train(
        actor,
        tokenizer,
        read_states(args.states),
        args.instruction.read_text(encoding="utf8"),
        values,
        preferences,
        args.output,
        epochs=args.epochs,
        max_steps=args.max_steps,
        save_every=args.save_every,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
