"""Localization and paired repair metrics for verified pre-2023 human prefixes."""
import argparse
from difflib import SequenceMatcher
import gzip
import hashlib
import importlib
import json
from pathlib import Path
from statistics import fmean

from external_goldmine_eval import ROOT, REFERENCE, detector, load_edits, prompts, write_rows

SEEDS = ("phase1_scaleup/08_phase15_surgical_upgrades/ws1_full36j_topup/frontier_36j_72seeds_216_articles.jsonl.gz",
         "phase1_scaleup/03_rdit_econometrics/cloud_outputs/llm_anchor_showcase.jsonl.gz")


def seed_years(root):
    years = {}
    for name in SEEDS:
        with gzip.open(root / name, "rt", encoding="utf8") as stream:
            for r in map(json.loads, stream):
                if r["era"] == "Pre_LLM" and 0 < r["pub_year"] < 2023:
                    years[r.get("seed_id") or r["paper_id"]] = r["pub_year"]
    return years


def build_hybrid_benchmark(data, root, split_sentences, count=200):
    years = seed_years(root)
    if count < 1:
        raise ValueError("Positive cohort size required")
    with gzip.open(data / "real_counterfactual_eval_pairs.jsonl.gz", "rt", encoding="utf8") as stream:
        pairs = [r for r in map(json.loads, stream) if r["is_unseen_test_journal"] and
                 r["alignment_level"] == "paragraph" and r["seed_id"] in years]
    rows, seen = [], set()
    for r in sorted(pairs, key=lambda item: item["pair_id"]):
        human, llm = [split_sentences(r[k]) for k in ("human_text","llm_text")]
        if min(len(human),len(llm)) < 3:
            continue
        seed = int(hashlib.sha256(r["pair_id"].encode()).hexdigest(), 16)
        k = 3 + seed % min(4, len(human)-2)
        m = 3 + (seed//4) % min(4, len(llm)-2)
        prefix = " ".join(human[:k])
        tail = " ".join(llm[-m:])
        hybrid = prefix+" "+tail
        if hybrid in seen or any(s in human for s in llm[-m:]) or len(split_sentences(hybrid)) != k+m:
            continue
        seen.add(hybrid)
        rows.append(dict(id=r["pair_id"], dataset="Hybrid", source=hybrid, human_prefix=prefix,
                         human_prefix_sentences=k, continuation_sentences=m, true_split=k/(k+m),
                         human_control=" ".join(human), paper_id=r["paper_id"], pub_year=years[r["seed_id"]],
                         model_family=r["model_family"], regime=r["regime"], discipline=r["discipline"],
                         section_role=r["section_role"]))
        if len(rows) == count:
            break
    if not rows:
        raise ValueError("No eligible human and model passages")
    return rows


def evaluate(row, candidate, model, env):
    source, d, role = row["source"], row["discipline"], row["section_role"]
    split = model.rhythm.split_sentences
    before = model.localize_cusum(source, d, role)
    after = model.localize_cusum(candidate, d, role) if len(split(candidate)) >= 4 else None
    prefix = " ".join(split(candidate)[:row["human_prefix_sentences"]])
    gates = importlib.import_module("sciedit_env.gate0_invariants")
    a, b = (gates.extract_invariants(t) for t in (row["human_prefix"], prefix))
    fidelity = SequenceMatcher(None, row["human_prefix"].split(), prefix.split(), autojunk=False).ratio()
    old_prob = model.score(source,d,role)["v22_probability"]
    new_prob = model.score(candidate,d,role)["v22_probability"] if split(candidate) else None
    return dict(id=row["id"], paper_id=row["paper_id"], true_split=row["true_split"],
                human_prefix_sentences=row["human_prefix_sentences"], human_prefix_preservation=fidelity,
                prefix_anchors_preserved=all(a[k]==b[k] for k in ("numbers","units","statistics","citations")),
                cusum_split_before=before["cusum"], cusum_mae_before=abs(before["cusum"]-row["true_split"]),
                cusum_max_stat_before=before["cusum_max_stat"], cusum_max_stat_after=after and after["cusum_max_stat"],
                cusum_peak_reduction=before["cusum_max_stat"]-after["cusum_max_stat"] if after else None,
                v22_prob_delta=new_prob-old_prob if new_prob is not None else None,
                gate0_pass_rate=int(env.score_passage(source,candidate,d)["gate0_pass"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT/"data")
    p.add_argument("--paper7-root", type=Path, default=REFERENCE)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--export-prompts", type=Path)
    p.add_argument("--edits", type=Path, action="append", default=[])
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run-validate", action="store_true")
    args = p.parse_args()
    model = detector(args.paper7_root)
    env = importlib.import_module("sciedit_env").SciEditEnv()
    rows = build_hybrid_benchmark(args.data,args.paper7_root,model.rhythm.split_sentences,args.limit)
    if args.dry_run_validate:
        sample = next(r for r in rows if len(model.rhythm.split_sentences(r["human_control"]))>=4)
        identity = evaluate(sample,sample["source"],model,env)
        control = model.localize_cusum(sample["human_control"])
        assert identity["cusum_peak_reduction"]==0 and identity["human_prefix_preservation"]==1
        print(json.dumps(dict(pairs=len(rows), papers=len({r["paper_id"] for r in rows}),
                              pure_human_peak=control["cusum_max_stat"], identity_control=identity)))
        return
    if args.export_prompts:
        write_rows(args.export_prompts, prompts(rows))
    if args.output:
        if not args.edits:
            p.error("--output requires candidate edits")
        results = [dict(arm=name, **evaluate(row,values[row["id"]],model,env))
                   for name,values in load_edits(args.edits,rows).items() for row in rows]
        write_rows(args.output, results)
        summary = {}
        for name in sorted({r["arm"] for r in results}):
            group = [r for r in results if r["arm"]==name]
            summary[name] = {}
            for key in ("cusum_mae_before","human_prefix_preservation","prefix_anchors_preserved",
                        "cusum_peak_reduction","v22_prob_delta","gate0_pass_rate"):
                values = [r[key] for r in group if r[key] is not None]
                summary[name][key] = dict(n=len(values),mean=fmean(values) if values else None)
        print(json.dumps(summary))
    elif not args.export_prompts:
        p.error("Choose a prompt export or a scored output")


if __name__ == "__main__":
    main()
