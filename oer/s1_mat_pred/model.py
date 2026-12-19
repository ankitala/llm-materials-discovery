import torch
from torch import nn
from torch.nn import functional as F

from ..backbone import language_stack, last_blocks


class PredictionHead(nn.Sequential):
    def __init__(self, hidden, output, widths=(2048, 2048, 1024), dropout=0.1):
        layers = []
        for width in widths:
            layers.extend((nn.Linear(hidden, width), nn.ReLU(), nn.Dropout(dropout)))
            hidden = width
        super().__init__(*layers, nn.Linear(hidden, output))


class S1MatPred(nn.Module):
    def __init__(self, model, task, widths=(2048, 2048, 1024), dropout=0.1, unfrozen=4):
        super().__init__()
        if task not in {"eta", "rank"}:
            raise ValueError("Unknown task")
        self.settings = dict(task=task, widths=tuple(widths), dropout=dropout, unfrozen=unfrozen)
        self.task = task
        self.backbone, _ = language_stack(model)
        self.backbone.requires_grad_(False)
        for layer in last_blocks(self.backbone, unfrozen):
            layer.float().requires_grad_(True)
        hidden = self.backbone.get_input_embeddings().weight.shape[-1]
        self.attn_query = nn.Parameter(torch.randn(hidden))
        self.head = PredictionHead(hidden, 2 if task == "eta" else 1, widths, dropout)

    def forward(self, input_ids, attention_mask, labels=None):
        mask = attention_mask.bool()
        if not mask.any(dim=1).all():
            raise ValueError("Empty text")
        states = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
        ).last_hidden_state
        states = states.float()
        query = self.attn_query / self.attn_query.numel() ** 0.5
        scores = (states * query).sum(dim=-1).masked_fill(~mask, -torch.inf)
        pooled = (states * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        outputs = self.head(pooled).float()
        if labels is not None:
            labels = labels.to(device=outputs.device, dtype=torch.float32)
            if labels.shape != outputs.shape[:1] or not labels.isfinite().all():
                raise ValueError("Invalid target")
        if self.task == "rank":
            logits = outputs.squeeze(-1)
            result = dict(pred=logits.sigmoid(), logits=logits)
            if labels is not None:
                if not ((labels == 0) | (labels == 1)).all():
                    raise ValueError("Expected binary preferences")
                result["loss"] = F.binary_cross_entropy_with_logits(logits, labels)
        else:
            mu, raw = outputs.unbind(dim=-1)
            scale = F.softplus(raw) + 1e-6
            result = dict(pred=mu, scale=scale)
            if labels is not None:
                result["loss"] = ((2 * scale).log() + (labels - mu).abs() / scale).mean()
        return result
