"""Write a LightFair text encoder as a gym submission.

A submission directory holds ``text_encoder.safetensors`` (LoRA factors keyed
``<CLIPTextModel linear module>.lora_A`` / ``.lora_B``, with the LoRA scale
folded into ``lora_B``) and ``schedule.json`` (Eq. 14 two-stage sampling: the
original encoder for t >= tau, the debiased one for t < tau).

CLI: python -m method.lightfair.export --peft-dir <adapter dir> --out-dir runs/x --tau-fraction 0.75
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def lora_factors(peft_model) -> dict:
    factors = {}
    for name, module in peft_model.named_modules():
        lora_a = getattr(module, "lora_A", None)
        if not isinstance(lora_a, torch.nn.ModuleDict) or "default" not in lora_a:
            continue
        a = module.lora_A["default"].weight.detach().float()
        b = module.lora_B["default"].weight.detach().float() * float(module.scaling["default"])
        base = name
        for prefix in ("base_model.model.", "base_model."):
            if base.startswith(prefix):
                base = base[len(prefix) :]
                break
        factors[f"{base}.lora_A"] = a.to(torch.float16).contiguous().cpu()
        factors[f"{base}.lora_B"] = b.to(torch.float16).contiguous().cpu()
    if not factors:
        raise ValueError("no LoRA layers found")
    return factors


def schedule_for_tau(tau_fraction: float, num_train_timesteps: int = 1000) -> dict:
    switch = int(round(tau_fraction * num_train_timesteps))
    switch = max(0, min(num_train_timesteps, switch))
    return {
        "segments": [
            {"t_min": switch, "t_max": num_train_timesteps, "encoder": "base"},
            {"t_min": 0, "t_max": switch, "encoder": "method"},
        ],
        "note": f"LightFair two-stage sampling (Eq. 14), tau = {tau_fraction} T",
    }


def write_submission(out_dir: Path, factors: dict, tau_fraction: float, metadata: dict | None = None):
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(factors, str(out_dir / "text_encoder.safetensors"))
    (out_dir / "schedule.json").write_text(json.dumps(schedule_for_tau(tau_fraction), indent=2), encoding="utf-8")
    if metadata is not None:
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peft-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau-fraction", type=float, default=0.75)
    ap.add_argument("--text-encoder-path", default="data/downloads/sd-v1-5")
    args = ap.parse_args()
    from peft import PeftModel
    from transformers import CLIPTextModel

    base = CLIPTextModel.from_pretrained(
        args.text_encoder_path, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float32, local_files_only=True
    )
    model = PeftModel.from_pretrained(base, args.peft_dir)
    factors = lora_factors(model)
    write_submission(
        Path(args.out_dir),
        factors,
        args.tau_fraction,
        {"source": str(args.peft_dir), "tau_fraction": args.tau_fraction, "lora_tensors": len(factors)},
    )
    print(f"wrote {len(factors)} tensors to {args.out_dir}")


if __name__ == "__main__":
    main()
