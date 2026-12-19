import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__


def language_stack(model):
    for path in (
        "model.language_model.model",
        "model.language_model",
        "language_model.model",
        "language_model",
        "model.model",
        "model",
        "transformer",
        "",
    ):
        node = model
        for part in path.split(".") if path else ():
            node = getattr(node, part, None)
        for attr in ("layers", "h", "blocks"):
            blocks = getattr(node, attr, None)
            if isinstance(blocks, torch.nn.ModuleList) and len(blocks):
                return node, blocks
    raise ValueError("Unrecognized text backbone")


def last_blocks(model, count):
    _, blocks = language_stack(model)
    if not 1 <= count <= len(blocks):
        raise ValueError("Invalid transformer block count")
    return list(blocks)[-count:]


def load_backbone(path, device, trust_remote_code=False):
    opts = dict(local_files_only=True, trust_remote_code=trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(path, **opts)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Undefined padding and end tokens")
        tokenizer.pad_token = tokenizer.eos_token
    mixed = torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()
    keyword = "dtype" if tuple(map(int, __version__.split(".")[:2])) >= (4, 56) else "torch_dtype"
    opts[keyword] = torch.bfloat16 if mixed else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, **opts)
    return model, tokenizer


def encode(tokenizer, texts, device, max_length):
    batch = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    return {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}


def trainable_state(model):
    return {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}


def restore(model, state):
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != state.keys() or any(
        trainable[k].shape != v.shape for k, v in state.items()
    ):
        raise ValueError("Parameter mismatch")
    with torch.no_grad():
        for k, v in state.items():
            trainable[k].copy_(v)
