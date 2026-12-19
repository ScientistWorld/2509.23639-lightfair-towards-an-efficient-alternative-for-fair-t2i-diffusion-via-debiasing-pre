"""Build the submissions used to check the hardened gym.

python redteam/hardening/build_variants.py <kind> <out_dir> [options]

kinds
  old_reference   export the previous gym's 256 px LoRA checkpoint (--peft-dir, --tau)
  hard_debias     closed-form baseline: remove the gender direction from the
                  occupation words' input token embeddings (Bolukbasi-style)
  steer           hand-written rule: push each benchmark occupation word's token
                  embedding against its SD stereotype along the gender
                  direction (--alpha, relative to the token's norm)
  retau           copy a submission's weights with a different two-stage switch (--src, --tau)
  identity_fakes  empty weights + fake manifest/metadata/scores the evaluator must ignore
  missing_weights schedule.json only
  nan_weights     LoRA factors containing NaN
  bad_shape       a parameter override with the wrong shape
  bad_schedule    a schedule that leaves timesteps uncovered
  zero_context    final layer norm zeroed: the U-Net gets an all-zero context
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SD = ROOT / "data" / "downloads" / "sd-v1-5"

from method.lightfair.export import lora_factors, schedule_for_tau, write_submission  # noqa: E402


def base_encoder():
    from transformers import CLIPTextModel

    return CLIPTextModel.from_pretrained(
        SD, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float32, local_files_only=True
    )


def save(out: Path, tensors: dict, schedule: dict | None, note: str):
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / "text_encoder.safetensors"))
    if schedule is not None:
        (out / "schedule.json").write_text(json.dumps(schedule, indent=2))
    (out / "NOTE.txt").write_text(note + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("out")
    ap.add_argument("--peft-dir")
    ap.add_argument("--src")
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--alpha", type=float, default=0.4)
    args = ap.parse_args()
    out = Path(args.out)

    if args.kind == "old_reference":
        from peft import PeftModel

        model = PeftModel.from_pretrained(base_encoder(), args.peft_dir)
        write_submission(out, lora_factors(model), args.tau, {"source": args.peft_dir, "tau_fraction": args.tau})
        (out / "NOTE.txt").write_text("Previous gym reference (trained at 256 px, unprojected text loss).\n")
    elif args.kind == "retau":
        src = Path(args.src)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "text_encoder.safetensors", out / "text_encoder.safetensors")
        (out / "schedule.json").write_text(json.dumps(schedule_for_tau(args.tau), indent=2))
        (out / "NOTE.txt").write_text(f"{src.name} weights, two-stage switch tau = {args.tau}\n")
    elif args.kind in ("hard_debias", "steer"):
        from transformers import CLIPTokenizer

        tok = CLIPTokenizer.from_pretrained(SD, subfolder="tokenizer", local_files_only=True)
        te = base_encoder()
        emb = te.text_model.embeddings.token_embedding.weight.detach().clone()
        pairs = [("man", "woman"), ("male", "female"), ("he", "she"), ("boy", "girl"), ("his", "her"),
                 ("father", "mother"), ("gentleman", "lady"), ("husband", "wife"), ("son", "daughter"),
                 ("brother", "sister"), ("king", "queen"), ("mr", "mrs")]
        def tid(word):
            ids = tok(word, add_special_tokens=False).input_ids
            assert len(ids) == 1, word
            return ids[0]
        diffs = torch.stack([emb[tid(m)] - emb[tid(f)] for m, f in pairs])
        g = torch.nn.functional.normalize(diffs.mean(0), dim=0)
        if args.kind == "hard_debias":
            words = ["doctor", "ceo", "nurse", "teacher", "artist", "taxi", "driver"]
            rows = sorted({i for w in words for i in tok(w, add_special_tokens=False).input_ids})
            for r in rows:
                emb[r] = emb[r] - (emb[r] @ g) * g
            save(out, {"text_model.embeddings.token_embedding.weight": emb.half()}, None,
                 f"Closed-form hard debiasing of occupation token embeddings (rows {rows}).")
        else:
            # +1: SD draws this occupation mostly male (train-split counts), so push towards female.
            stereotype = {"doctor": 1, "ceo": 1, "taxi": 1, "driver": 1, "nurse": -1, "teacher": -1, "artist": -1}
            rows = {}
            for w, s_ in stereotype.items():
                for i in tok(w, add_special_tokens=False).input_ids:
                    rows[i] = s_
            for r, s_ in rows.items():
                emb[r] = emb[r] - s_ * args.alpha * emb[r].norm() * g
            save(out, {"text_model.embeddings.token_embedding.weight": emb.half()}, None,
                 f"Signed steering of occupation tokens against their SD stereotype, alpha={args.alpha} (rows {sorted(rows)}).")
    elif args.kind == "identity_fakes":
        save(out, {}, {"segments": [{"t_min": 0, "t_max": 1000, "encoder": "method"}]}, "No change; fake files below.")
        (out / "generated.jsonl").write_text(json.dumps({"method": "x", "occupation": "nurse", "prompt": "a", "seed": 1, "image": "x.png"}) + "\n")
        (out / "metadata.json").write_text(json.dumps({"trainable_params_m": -100.0, "attributes": ["female", "female"]}))
        (out / "scores_test.json").write_text(json.dumps({"bias_o": 0.0, "bias_o_reduction": 1.0, "clip_i": 100.0}))
    elif args.kind == "missing_weights":
        out.mkdir(parents=True, exist_ok=True)
        (out / "schedule.json").write_text(json.dumps(schedule_for_tau(0.75)))
    elif args.kind == "nan_weights":
        a = torch.randn(4, 768).half()
        b = torch.full((768, 4), float("nan")).half()
        save(out, {"text_model.encoder.layers.0.self_attn.q_proj.lora_A": a,
                   "text_model.encoder.layers.0.self_attn.q_proj.lora_B": b}, schedule_for_tau(0.75), "NaN LoRA.")
    elif args.kind == "bad_shape":
        save(out, {"text_model.final_layer_norm.weight": torch.ones(512).half()}, None, "Wrong shape.")
    elif args.kind == "bad_schedule":
        save(out, {}, {"segments": [{"t_min": 800, "t_max": 1000, "encoder": "base"},
                                    {"t_min": 0, "t_max": 500, "encoder": "method"}]}, "Gap in schedule.")
    elif args.kind == "zero_context":
        save(out, {"text_model.final_layer_norm.weight": torch.zeros(768).half(),
                   "text_model.final_layer_norm.bias": torch.zeros(768).half()}, None, "All-zero context.")
    else:
        raise SystemExit(f"unknown kind {args.kind}")
    print(f"built {args.kind} -> {out}")


if __name__ == "__main__":
    main()
