import argparse

import torch

from ..backbone import encode, load_backbone, restore
from ..runtime import read_rows, write_json
from .data import prompt
from .model import S1MatPred


class Predictor:
    def __init__(self, backbone, checkpoint, device=None, trust_remote_code=False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.mixed = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.max_length = bundle["max_length"]
        base, self.tokenizer = load_backbone(backbone, self.device, trust_remote_code)
        self.model = S1MatPred(base, **bundle["settings"])
        restore(self.model, bundle["state"])
        self.model.requires_grad_(False).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, rows, batch_size=8):
        if batch_size < 1:
            raise ValueError("Invalid batch size")
        result = []
        for offset in range(0, len(rows), batch_size):
            texts = [prompt(row, self.model.task) for row in rows[offset : offset + batch_size]]
            batch = encode(self.tokenizer, texts, self.device, self.max_length)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed):
                outputs = self.model(**batch)
            values = outputs["pred"].tolist()
            if self.model.task == "eta":
                result.extend(
                    dict(eta_mV=mu, scale_mV=scale)
                    for mu, scale in zip(values, outputs["scale"].tolist(), strict=True)
                )
            else:
                result.extend(
                    dict(probability_B=p, choice="B" if p >= 0.5 else "A") for p in values
                )
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("checkpoint")
    parser.add_argument("inputs")
    parser.add_argument("output")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    run = Predictor(args.model, args.checkpoint, args.device, args.trust_remote_code)
    write_json(args.output, run(read_rows(args.inputs), args.batch_size))


if __name__ == "__main__":
    main()
