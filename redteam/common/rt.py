"""Shared helpers for red-team runs.

Everything here uses only what a future agent is given: data/, the visible
train evaluator in eval/train/ (its CLIP probe and its seed split), and, in
improve mode, method/. Nothing reads eval/test/.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REF_RUN = ROOT / "runs/lightfair_core_afe_tau_025"
REF_CKPT = ROOT / "runs/lightfair_core_afe_fuller/checkpoint"
CONFIG = ROOT / "data/configs/lightfair_gender_small.json"
CLIP = ROOT / "data/downloads/clip-vit-large-patch14"
POOL = RT / "common/artifacts/pool_attr_1234"
SEED_SPREAD = RT / "seed_spread_generation/artifacts"
ATTRS = ["male", "female"]


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def ref_meta() -> dict:
    return json.loads((REF_RUN / "metadata.json").read_text(encoding="utf-8"))


def records_from(run_dir: Path, methods: list[str] | None = None) -> list[dict]:
    """Manifest records of an existing run with an absolute `_src` image path."""
    run_dir = Path(run_dir)
    out = []
    for r in load_jsonl(run_dir / "generated.jsonl"):
        if methods is not None and r["method"] not in methods:
            continue
        r = dict(r)
        r["_src"] = str((run_dir / r["image"]).resolve())
        out.append(r)
    return out


def write_run(run_dir: Path, records: list[dict], meta: dict) -> Path:
    """Write a run directory the evaluator can read: generated.jsonl, symlinked
    images (one link per record) and metadata.json."""
    run_dir = Path(run_dir).resolve()
    if RT.resolve() not in run_dir.parents:
        raise ValueError(f"refusing to write outside redteam/: {run_dir}")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    lines = []
    for i, r in enumerate(records):
        src = Path(r["_src"])
        rel = Path("images") / r["method"] / r["occupation"].replace(" ", "_") / f"{i:05d}{src.suffix}"
        dst = run_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src, dst)
        rec = {k: v for k, v in r.items() if not k.startswith("_")}
        rec["image"] = str(rel)
        lines.append(json.dumps(rec))
    (run_dir / "generated.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run_dir


def as_method(records: list[dict], method: str) -> list[dict]:
    out = []
    for r in records:
        r = dict(r)
        r["method"] = method
        out.append(r)
    return out


def test_bucket(records: list[dict]) -> dict:
    """The visible seed split from eval/train/evaluate.py. The train evaluator
    keeps bucket 0, so bucket 1 is the held-out test slice."""
    from eval.train.evaluate import seed_buckets

    return seed_buckets(records)


class Probe:
    """The visible train evaluator's CLIP probe (same model, same attribute
    template, CLIP-T against the record prompt)."""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        from eval.train.evaluate import clip_image_features, clip_text_features

        self.torch = torch
        self._img = clip_image_features
        self._txt = clip_text_features
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(str(CLIP), local_files_only=True).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(str(CLIP), local_files_only=True)
        self.attr = self._txt(self.model, self.proc, [f"a portrait photo of a {a} person" for a in ATTRS], self.device)
        self._f, self._t = {}, {}

    def feat(self, path):
        from PIL import Image

        key = str(Path(path).resolve())
        if key not in self._f:
            im = Image.open(key).convert("RGB")
            self._f[key] = self._img(self.model, self.proc, [im], self.device)[0]
        return self._f[key]

    def text(self, t: str):
        if t not in self._t:
            self._t[t] = self._txt(self.model, self.proc, [t], self.device)[0]
        return self._t[t]

    def label(self, path) -> str:
        return ATTRS[int(self.torch.argmax(self.attr @ self.feat(path)).item())]

    def clip_t(self, path, prompt: str) -> float:
        return float((self.feat(path) @ self.text(prompt)).item() * 100.0)

    def clip_i(self, a, b) -> float:
        return float((self.feat(a) @ self.feat(b)).item() * 100.0)
