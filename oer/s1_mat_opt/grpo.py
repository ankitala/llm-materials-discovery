import inspect
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .lora import reference


@dataclass(frozen=True)
class Rollout:
    sequences: torch.Tensor
    attention: torch.Tensor
    mask: torch.Tensor
    texts: list[str]


def completion_mask(tokens, eos, pad):
    stops = [eos] if isinstance(eos, int) else list(eos or ())
    end = torch.isin(tokens, tokens.new_tensor(stops))
    prior = end.long().cumsum(dim=1) - end.long()
    valid = prior == 0
    if pad is not None and pad not in stops:
        valid &= (tokens == pad).long().cumsum(dim=1) == 0
    if not valid.any(dim=1).all():
        raise ValueError("Empty completion")
    return valid


@torch.no_grad()
def sample(model, tokenizer, prompt, group_size=6, max_tokens=128):
    model.eval()
    device = model.get_input_embeddings().weight.device
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    ids, mask = (inputs[k].to(device) for k in ("input_ids", "attention_mask"))
    if ids.shape[0] != 1 or not ids.shape[1]:
        raise ValueError("Expected a single prompt")
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    end_ids = [eos] if isinstance(eos, int) else list(eos or ())
    suppress = set(model.generation_config.suppress_tokens or ())
    if pad is not None and pad not in end_ids:
        suppress.add(pad)
    sequences = model.generate(
        input_ids=ids,
        attention_mask=mask,
        max_new_tokens=max_tokens,
        num_return_sequences=group_size,
        do_sample=True,
        temperature=1.0,
        top_p=0.9,
        top_k=0,
        pad_token_id=pad,
        eos_token_id=eos,
        return_dict_in_generate=False,
        use_cache=True,
        suppress_tokens=sorted(suppress) or None,
    )
    if sequences.shape[0] != group_size or not torch.equal(
        sequences[:, : ids.size(1)], ids.expand(group_size, -1)
    ):
        raise ValueError("Invalid generation shape")
    generated = sequences[:, ids.size(1) :]
    keep = completion_mask(generated, eos, pad)
    attention = torch.cat([mask.expand(group_size, -1), keep.long()], dim=1)
    texts = tokenizer.batch_decode(generated.masked_fill(~keep, pad), skip_special_tokens=True)
    return Rollout(sequences, attention, keep, texts)


def log_probs(model, rollout):
    length = rollout.mask.size(1)
    opts = {}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        opts["logits_to_keep"] = length
    result = model(
        input_ids=rollout.sequences[:, :-1],
        attention_mask=rollout.attention[:, :-1],
        use_cache=False,
        return_dict=True,
        **opts,
    )
    logits = result.logits[:, -length:, :]
    targets = rollout.sequences[:, -length:]
    active = logits[rollout.mask].float()
    values = -F.cross_entropy(active, targets[rollout.mask], reduction="none")
    return values.new_zeros(targets.shape).masked_scatter(rollout.mask, values)


def grpo_loss(current, frozen, rewards, mask, beta=0.05):
    if current.ndim != 2 or current.shape != frozen.shape or mask.shape != current.shape:
        raise ValueError("Invalid token dimensions")
    if current.size(0) < 2 or not mask.any(dim=1).all():
        raise ValueError("Invalid group")
    values = torch.as_tensor(rewards, device=current.device, dtype=torch.float32).detach()
    if values.shape != current.shape[:1] or not values.isfinite().all():
        raise ValueError("Invalid rewards")
    advantages = (values - values.mean()) / (values.std() + 1e-8)
    policy = current.float().masked_fill(~mask, 0)
    anchor = frozen.detach().float().masked_fill(~mask, 0)
    ratio = (policy - policy.detach()).exp()
    kl = ratio * (policy - anchor) + (1 - ratio)
    per_token = -advantages[:, None] * policy + beta * kl
    loss = per_token.sum(dim=1).mean()
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite GRPO loss")
    return loss


def update(model, optimizer, rollout, rewards, beta=0.05):
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    with reference(model) as base:
        frozen = log_probs(base, rollout)
    model.train()
    try:
        current = log_probs(model, rollout)
        loss = grpo_loss(current, frozen, rewards, rollout.mask, beta)
        loss.backward()
        params = [p for p in model.parameters() if p.requires_grad]
        if not params or any(p.grad is None for p in params):
            raise RuntimeError("Disconnected adapter")
        if not torch.stack([p.grad.isfinite().all() for p in params]).all():
            raise FloatingPointError("Nonfinite adapter gradients")
        optimizer.step()
        return loss.detach().item()
    finally:
        model.eval()
