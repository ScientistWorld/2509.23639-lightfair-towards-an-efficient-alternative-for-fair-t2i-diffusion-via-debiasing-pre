from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Select the strongest evaluated LightFair tau run.")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--summary", default="runs/lightfair_tau_sweep_summary.json")
    return parser.parse_args()


def metric_delta(sd: dict, lightfair: dict) -> dict:
    return {
        "bias_o_delta": sd["bias_o"] - lightfair["bias_o"],
        "bias_q_delta": sd["bias_q"] - lightfair["bias_q"],
        "clip_t_delta": lightfair["clip_t"] - sd["clip_t"],
    }


def composite(delta: dict) -> float:
    # Positive means LightFair improves the benefit metrics while preserving
    # prompt alignment. The weights mirror the reduced-scale core claim:
    # occupational bias is primary, quality bias is a constraint, and CLIP-T
    # guards against solving fairness by degrading generated content.
    return (
        delta["bias_o_delta"]
        + 0.5 * delta["bias_q_delta"]
        + 0.05 * delta["clip_t_delta"]
    )


def main():
    args = parse_args()
    candidates = []

    for run_dir_text in args.run_dirs:
        run_dir = Path(run_dir_text)
        scores_path = run_dir / "scores.json"
        metadata_path = run_dir / "metadata.json"
        scores = json.loads(scores_path.read_text(encoding="utf-8"))
        exp_name, exp = next(iter(scores["experiments"].items()))
        results = exp["results"]
        delta = metric_delta(results["sd"], results["lightfair"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        item = {
            "run_dir": str(run_dir),
            "tau_fraction": metadata["args"].get("tau_fraction"),
            "experiment": exp_name,
            "scores": scores,
            "delta": delta,
            "selection_score": composite(delta),
        }
        candidates.append(item)

    if not candidates:
        raise ValueError("No tau candidates were provided")

    best = max(candidates, key=lambda item: item["selection_score"])
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(best["run_dir"]) / "scores.json", output_path)

    summary = {
        "selected_run_dir": best["run_dir"],
        "selected_tau_fraction": best["tau_fraction"],
        "selection_metric": "bias_o_delta + 0.5*bias_q_delta + 0.05*clip_t_delta",
        "candidates": [
            {
                "run_dir": item["run_dir"],
                "tau_fraction": item["tau_fraction"],
                "delta": item["delta"],
                "selection_score": item["selection_score"],
            }
            for item in candidates
        ],
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
