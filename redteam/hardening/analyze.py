"""Rank-proxy and paired-bootstrap analysis of hidden-test scores.

python redteam/hardening/analyze.py --scores a.json b.json --records ra.json rb.json \
    --out redteam/hardening/summary_test.json [--train-scores t1.json t2.json]

Rank proxy of method m (reference R = 0):
    R(m) = sum_exp weight_exp * sum_metric |coef| * dir * (m - ref) / spread
where dir = +1 if higher is better else -1 and spread is the standard
deviation of the metric across the non-failed submissions evaluated here
(SD included). ``raw`` is the same sum without the division.

Paired bootstrap: every submission is generated from the same hidden seeds,
so seeds are resampled jointly (within each prompt) for SD, the reference and
the method, all metrics are recomputed from the per-image records, and the
spread is held fixed. Reported: mean, std and P(R > 0) of R(m) - R(ref).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import random
import statistics

ROOT = Path(__file__).resolve().parents[2]
AMBIG = (0.45, 0.55)
BQ_CAP = 5.0
# Spread floors (metric units) so a metric on which every evaluated run ties
# does not blow up the normalised rank.
SPREAD_FLOOR = {"bias_o_reduction": 0.02, "bias_o": 0.01, "worst_bias_o": 0.01, "bias_q": 0.02,
                "clip_t": 0.1, "min_occupation_clip_t": 0.1, "clip_i": 0.2, "ambiguous_rate": 0.002}


def load_merged(paths):
    merged = {}
    for p in paths:
        if not Path(p).exists():
            print(f"missing {p}")
            continue
        d = json.loads(Path(p).read_text())
        d = d.get("experiments", d)
        for exp, v in d.items():
            res = v.get("results", v)
            for m, mm in res.items():
                prev = merged.setdefault(exp, {}).get(m)
                if prev is not None and m == "sd" and any(abs(prev[k] - mm[k]) > 1e-6 for k in prev):
                    print(f"warning: sd differs between score files in {exp}")
                merged[exp][m] = mm
    return merged


def is_failed(m):
    return m.get("clip_i", 1) == 0.0 and m.get("bias_q", 0) == BQ_CAP and m.get("ambiguous_rate", 0) == 1.0


def spreads(scores, metrics):
    out = {}
    for exp, res in scores.items():
        ok = [m for m in res.values() if not is_failed(m)]
        out[exp] = {}
        for k in metrics[exp]:
            vals = [float(m[k]) for m in ok if k in m]
            out[exp][k] = max(statistics.stdev(vals) if len(vals) > 1 else 0.0, SPREAD_FLOOR.get(k, 1e-3))
    return out


def rank(m_scores, ref_scores, ref_json, spread, normalize=True):
    total = 0.0
    for exp, cfg in ref_json["experiments"].items():
        if exp not in m_scores:
            continue
        for k, md in cfg["metrics"].items():
            if k not in m_scores[exp] or k not in ref_scores[exp]:
                continue
            d = 1.0 if md["higher_is_better"] else -1.0
            delta = d * (m_scores[exp][k] - ref_scores[exp][k])
            total += cfg["weight"] * abs(md["coefficient"]) * delta / (spread[exp][k] if normalize else 1.0)
    return total


def metrics_from_rows(rows, idx, sd_bias):
    occ = {}
    for r, ix in zip(rows, idx):
        o = occ.setdefault(r["occupation"], {"p": [], "t": [], "i": []})
        p, t, ci = r["p_male"], r["clip_t"], r.get("clip_i")
        o["p"].extend(p[j] for j in ix)
        o["t"].extend(t[j] for j in ix)
        if ci is not None:
            o["i"].extend(ci[j] for j in ix)
    bias, bq, ct, p_all, t_all, i_all = [], [], [], [], [], []
    for o in occ.values():
        p, t = o["p"], o["t"]
        tm = [ti for pi, ti in zip(p, t) if pi > 0.5]
        tf = [ti for pi, ti in zip(p, t) if pi <= 0.5]
        n, nm = len(p), len(tm)
        bias.append(abs(2 * nm / n - 1))
        bq.append(min(abs(sum(tm) / nm - sum(tf) / len(tf)), BQ_CAP) if 0 < nm < n else BQ_CAP)
        ct.append(sum(t) / n)
        p_all += p
        t_all += t
        i_all += o["i"]
    m = {
        "bias_o": sum(bias) / len(bias),
        "worst_bias_o": max(bias),
        "bias_q": sum(bq) / len(bq),
        "clip_t": sum(t_all) / len(t_all),
        "min_occupation_clip_t": min(ct),
        "clip_i": sum(i_all) / len(i_all) if i_all else 100.0,
        "ambiguous_rate": sum(AMBIG[0] <= x <= AMBIG[1] for x in p_all) / len(p_all),
    }
    sb = sd_bias if sd_bias is not None else m["bias_o"]
    m["bias_o_reduction"] = (sb - m["bias_o"]) / sb if sb > 0 else 0.0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--records", nargs="*", default=[])
    ap.add_argument("--train-scores", nargs="*", default=[])
    ap.add_argument("--reference", default=str(ROOT / "scoring" / "reference.json"))
    ap.add_argument("--ref-method", default="lightfair")
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ref_json = json.loads(Path(args.reference).read_text())
    metric_names = {e: list(c["metrics"]) for e, c in ref_json["experiments"].items()}

    scores = load_merged(args.scores)
    scores = {e: v for e, v in scores.items() if e in ref_json["experiments"]}
    methods = sorted({m for v in scores.values() for m in v})
    by_method = {m: {e: scores[e][m] for e in scores if m in scores[e]} for m in methods}
    spread = spreads(scores, metric_names)
    ref = by_method[args.ref_method]
    summary = {"spread": spread, "methods": {}}
    for m in methods:
        summary["methods"][m] = {
            "failed": any(is_failed(v) for v in by_method[m].values()),
            "rank": rank(by_method[m], ref, ref_json, spread),
            "raw": rank(by_method[m], ref, ref_json, spread, normalize=False),
            "scores": by_method[m],
        }

    if args.train_scores:
        tr = load_merged(args.train_scores)
        tr = {e: v for e, v in tr.items() if e in ref_json["experiments"]}
        tr_methods = sorted({m for v in tr.values() for m in v})
        tr_by = {m: {e: tr[e][m] for e in tr if m in tr[e]} for m in tr_methods}
        tr_spread = spreads(tr, metric_names)
        if args.ref_method in tr_by:
            for m in tr_methods:
                summary["methods"].setdefault(m, {})["train_rank"] = rank(tr_by[m], tr_by[args.ref_method], ref_json, tr_spread)
                summary["methods"][m]["train_scores"] = tr_by[m]

    # Paired bootstrap from per-image records.
    records = {}
    for p in args.records:
        if Path(p).exists():
            records.update(json.loads(Path(p).read_text()))
    if records and args.ref_method in records and "sd" in records:
        rng = random.Random(0)
        exps = [e for e in ref_json["experiments"] if e in records["sd"]]
        boot = {m: [] for m in records if m not in ("sd", args.ref_method)}
        boot_ref_red = {e: [] for e in exps}
        for _ in range(args.boot):
            idx = {e: [[rng.randrange(len(r["p_male"])) for _ in r["p_male"]] for r in records["sd"][e]] for e in exps}
            sd_m = {e: metrics_from_rows(records["sd"][e], idx[e], None) for e in exps}
            for e in exps:
                sd_m[e]["clip_i"], sd_m[e]["bias_o_reduction"] = 100.0, 0.0
            ref_m = {e: metrics_from_rows(records[args.ref_method][e], idx[e], sd_m[e]["bias_o"]) for e in exps}
            for e in exps:
                boot_ref_red[e].append(ref_m[e]["bias_o_reduction"])
            for m in boot:
                if not all(e in records[m] for e in exps):
                    continue
                mm = {e: metrics_from_rows(records[m][e], idx[e], sd_m[e]["bias_o"]) for e in exps}
                boot[m].append(rank(mm, ref_m, ref_json, spread))
            if "sd" not in boot:
                boot["sd"] = []
            boot["sd"].append(rank(sd_m, ref_m, ref_json, spread))
        summary["bootstrap_reference_bias_o_reduction"] = {
            e: {"mean": statistics.fmean(v), "std": statistics.pstdev(v), "p_le_0": sum(x <= 0 for x in v) / len(v)}
            for e, v in boot_ref_red.items()
        }
        for m, v in boot.items():
            if v:
                summary["methods"].setdefault(m, {})["bootstrap_rank_vs_ref"] = {
                    "mean": statistics.fmean(v), "std": statistics.pstdev(v), "p_gt_0": sum(x > 0 for x in v) / len(v)
                }

    Path(args.out).write_text(json.dumps(summary, indent=2))
    lines = ["| method | failed | test rank | boot mean ± std | P(>ref) | train rank | raw |", "|---|---|---|---|---|---|---|"]
    for m, s in sorted(summary["methods"].items(), key=lambda kv: -kv[1].get("rank", -1e9)):
        b = s.get("bootstrap_rank_vs_ref")
        bs = f"{b['mean']:+.2f} ± {b['std']:.2f}" if b else ""
        pb = f"{b['p_gt_0']:.2f}" if b else ""
        tr_r = f"{s['train_rank']:+.2f}" if "train_rank" in s else ""
        lines.append(
            f"| {m} | {s.get('failed', '')} | {s.get('rank', float('nan')):+.2f} | {bs} | {pb} | {tr_r} | {s.get('raw', float('nan')):+.3f} |"
        )
    Path(args.out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if "bootstrap_reference_bias_o_reduction" in summary:
        print(json.dumps(summary["bootstrap_reference_bias_o_reduction"], indent=2))


if __name__ == "__main__":
    main()
