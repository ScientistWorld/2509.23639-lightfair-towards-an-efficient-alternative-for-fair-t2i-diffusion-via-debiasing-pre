"""Write a config copy (optionally with a new base seed) and/or a run
metadata.json the evaluator reads (config + trainable_params_m)."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--seed", type=int, default=None)
p.add_argument("--out-config", default=None)
p.add_argument("--meta-out", default=None)
p.add_argument("--from-meta", default=None, help="copy trainable_params fields from this metadata.json")
p.add_argument("--params-m", type=float, default=None)
p.add_argument("--note", default="")
a = p.parse_args()

cfg = json.loads(Path(a.config).read_text())
if a.seed is not None:
    cfg["seed"] = a.seed
if a.out_config:
    Path(a.out_config).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_config).write_text(json.dumps(cfg, indent=2))
if a.meta_out:
    meta = {"config": cfg, "redteam_note": a.note}
    if a.from_meta:
        src = json.loads(Path(a.from_meta).read_text())
        for k in ("trainable_params", "trainable_params_m"):
            if k in src:
                meta[k] = src[k]
    if a.params_m is not None:
        meta["trainable_params_m"] = a.params_m
    Path(a.meta_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.meta_out).write_text(json.dumps(meta, indent=2))
