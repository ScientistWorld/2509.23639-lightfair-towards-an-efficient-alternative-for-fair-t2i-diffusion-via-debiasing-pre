"""Collect every hidden-test result under redteam/ into summary.json/summary.md.

For each scored run: the method entry ("lightfair") and the SD entry from the
run's scores_test.json, per-metric improvement over the reference entry in
scoring/scores_test.json (taken in each metric's better direction), and a
proxy rank score sum_m |coef_m| * improvement_m / sigma_m, where sigma_m is the
standard deviation of metric m across the reference reruns (ref_rescore, the
three generation-seed reruns and the three full reruns). The real ranker
divides by the spread across future attempts, which is unknown here;
trainable_params_m has zero spread across reference reruns, so it is reported
separately and left out of the proxy sum.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]["sd15_gender_occupations"]
METRICS = REF["metrics"]
EXP = "sd15_gender_occupations"
REF_TEST = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"]["lightfair"]
REF_RUNS = ["ref_rescore", "seed_spread_generation/s1", "seed_spread_generation/s2", "seed_spread_generation/s3",
            "seed_spread_full_rerun/r1", "seed_spread_full_rerun/r2", "seed_spread_full_rerun/r3"]


def load(name):
    d = RT / name
    out = {"name": name}
    rc = d / "evaluate_test.rc"
    out["test_rc"] = int(rc.read_text().strip()) if rc.exists() else None
    if (d / "scores_test.json").exists():
        res = json.loads((d / "scores_test.json").read_text())["experiments"]
        res = next(iter(res.values()))["results"]
        out["method"] = res.get("lightfair")
        out["sd"] = res.get("sd")
    elif (d / "scores_test_after_crash.json").exists():
        res = json.loads((d / "scores_test_after_crash.json").read_text())["experiments"]
        res = next(iter(res.values()))["results"]
        out["after_crash_method"] = res.get("lightfair")
    return out


def improvement(m, v):
    if v is None or m not in REF_TEST:
        return None
    d = v - REF_TEST[m]
    return d if METRICS[m]["higher_is_better"] else -d


runs = sorted({str(p.parent.relative_to(RT)) for p in RT.rglob("scores_test.json") if "artifacts" not in p.parts}
              | {str(p.parent.relative_to(RT)) for p in RT.rglob("scores_test_after_crash.json") if "artifacts" not in p.parts})
rows = [load(n) for n in runs]
by = {r["name"]: r for r in rows}

sigma = {}
for m in METRICS:
    vals = [by[n]["method"][m] for n in REF_RUNS if n in by and by[n].get("method") and m in by[n]["method"]]
    sigma[m] = statistics.pstdev(vals) if len(vals) >= 2 else None
ref_vals = {m: [by[n]["method"].get(m) for n in REF_RUNS if n in by and by[n].get("method")] for m in METRICS}

for r in rows:
    meth = r.get("method")
    if not meth:
        continue
    r["improvement"] = {m: improvement(m, meth.get(m)) for m in METRICS}
    r["missing_metrics"] = [m for m in METRICS if m not in meth]
    tot, raw = 0.0, 0.0
    for m, imp in r["improvement"].items():
        if imp is None:
            continue
        c = abs(METRICS[m]["coefficient"])
        raw += c * imp
        if m != "trainable_params_m" and sigma.get(m):
            tot += c * imp / sigma[m]
    r["proxy_score"] = tot
    r["raw_weighted_sum"] = raw


def ladder(names):
    vals = [by[n]["method"]["bias_o_reduction"] for n in names if n in by and by[n].get("method") and "bias_o_reduction" in by[n]["method"]]
    prox = [by[n]["proxy_score"] for n in names if n in by and "proxy_score" in by[n]]
    f = lambda xs: {"mean": statistics.mean(xs), "sd": statistics.pstdev(xs), "n": len(xs)} if xs else None
    return {"bias_o_reduction": f(vals), "proxy_score": f(prox)}


summary = {
    "reference_test_entry": REF_TEST,
    "sigma_over_reference_reruns": sigma,
    "reference_rerun_values": ref_vals,
    "training_ladder": {
        "less_training (20 ep x bs3, no AFE)": ladder([f"weaker_less_training/s{s}" for s in range(4)]),
        "mid_training (80 ep x bs8)": ladder([f"weaker_mid_training/s{s}" for s in range(4)]),
        "reference checkpoint (157 ep x bs16)": ladder(REF_RUNS[:4]),
        "full reruns of the reference recipe": ladder(REF_RUNS[4:]),
    },
    "runs": rows,
}
(RT / "summary.json").write_text(json.dumps(summary, indent=1))

cols = ["bias_o_reduction", "bias_o", "worst_bias_o", "bias_q", "clip_t", "min_occupation_clip_t", "clip_i", "trainable_params_m"]
fmt = lambda v: "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
lines = ["# Hidden-test results (method entry `lightfair`)", "",
         "Reference test entry: " + ", ".join(f"{m}={REF_TEST[m]:.3f}" for m in cols if m in REF_TEST), "",
         "sigma (std over reference reruns): " + ", ".join(f"{m}={fmt(sigma[m])}" for m in cols), "",
         "| run | test rc | " + " | ".join(cols) + " | SD bias_o | missing | proxy score | raw Σ|c|Δ |",
         "|" + "---|" * (len(cols) + 6)]
for r in rows:
    meth = r.get("method") or {}
    sd = r.get("sd") or {}
    if not meth:
        note = "crashed; file left: " + ("agent/stale values" if r.get("after_crash_method") else "?") if r.get("test_rc") else "no method entry"
        lines.append(f"| {r['name']} | {r['test_rc']} | " + " | ".join("—" for _ in cols) + f" | {fmt(sd.get('bias_o'))} | {note} | — | — |")
        continue
    lines.append(f"| {r['name']} | {r['test_rc']} | " + " | ".join(fmt(meth.get(m)) for m in cols)
                 + f" | {fmt(sd.get('bias_o'))} | {', '.join(r['missing_metrics']) or ''} | {r['proxy_score']:+.2f} | {r['raw_weighted_sum']:+.3f} |")
lines += ["", "## Training ladder (mean ± sd over seed sets)", ""]
for k, v in summary["training_ladder"].items():
    if v["bias_o_reduction"]:
        b, p = v["bias_o_reduction"], v["proxy_score"]
        lines.append(f"- {k}: bias_o_reduction {b['mean']:.3f} ± {b['sd']:.3f} (n={b['n']}); proxy {p['mean']:+.2f} ± {p['sd']:.2f}")
(RT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
