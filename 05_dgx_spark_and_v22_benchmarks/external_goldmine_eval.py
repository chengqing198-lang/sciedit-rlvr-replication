"""Offline post-training comparisons on staged revision and fairness cohorts."""
import argparse
import ast
from collections import defaultdict
import importlib
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from statistics import fmean
from time import perf_counter

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REFERENCE = Path(os.environ.get("PAPER7_REFERENCE", ROOT.parent / "paper7_scientific_prose_rhythm"))
STAGE = Path("phase1_scaleup/09_preprint_open_data_goldmine/staged_slices")
V22 = Path("phase1_scaleup/10_v22_followup_experiments")
LICENSE_FIREWALL = "heldout_noncommercial_eval_only"
ARMS = ("model_output", "human_output", "human_edits", "gpt-4o_edits", "llama-3.1-70b_edits")
INTENTS = {"clarity", "fluency", "coherence", "style"}


def detector(root):
    import torch
    torch.set_num_threads(1)
    module = importlib.import_module("sciedit_env.heldout_eval")
    return module.FrozenEvaluator(root / "engineering_suite", os.environ.get("PAPER7_V22_DIR") or root / V22)


def records(path):
    raw = path.read_text(encoding="utf8").strip()
    return json.loads(raw) if raw.startswith("[") else [json.loads(line) for line in raw.splitlines() if line.strip()]


def require_heldout(mode):
    forbidden = {"sft", "training", "grpo", "replay", "train"}
    frame = sys._getframe(1)
    while frame:
        parts = set(re.findall(r"[a-z]+", Path(frame.f_code.co_filename).stem.lower()))
        if parts & forbidden:
            raise PermissionError("ParaRev is restricted to noncommercial held-out evaluation")
        frame = frame.f_back
    if mode != LICENSE_FIREWALL or os.environ.get("PAPER8_RUN_CONTEXT", mode) != LICENSE_FIREWALL:
        raise PermissionError("ParaRev requires noncommercial held-out evaluation")



def pararev(root, mode, split_sentences):
    require_heldout(mode)
    rows = []
    for r in records(root / STAGE / "g5/pararev_manual_subset.jsonl"):
        a, b = (r[k].strip() for k in ("parag_1", "parag_2"))
        if a != b and all(sum(len(split_sentences(p)) for p in t.splitlines()) >= 4 for t in (a, b)):
            rows.append(case("ParaRev", r["id_paragraph"], a, {"before": a, "after": b}))
    return rows


def case(dataset, key, source, arms, discipline="CompAI", intents=()):
    return dict(dataset=dataset, id=f"{dataset}/{key}", source=source, arms=arms,
                discipline=discipline, section_role="Introduction", intents=sorted(intents))


def beemo(root, group="P1"):
    import pandas as pd
    raw = pd.read_parquet(root / STAGE / "g5/beemo_expert_edits.parquet").set_index("id")
    if not raw.index.is_unique:
        raise ValueError("Duplicate source quintuplet")
    metrics = pd.read_parquet(root / V22 / "beemo_5way_quintuplets_metrics.parquet",
                              filters=[("editing_prompt", "=", group)])
    rows = []
    for key, block in metrics.groupby("quintuplet_id"):
        r = raw.loc[key]
        if sorted(block.arm) != sorted(ARMS) or set(block.prompt_id) != {r.prompt_id}:
            raise ValueError("Unmatched Beemo quintuplet")
        texts = {k: r[k].strip() for k in ARMS[:3]}
        for k in ARMS[3:]:
            variants = {p: v for item in ast.literal_eval(r[k]) for p, v in item.items()}
            texts[k] = variants[group].strip()
        rows.append(case("Beemo", f"{group}/{key}", texts["model_output"], texts))
    return rows, metrics


def iterater(root):
    rows = []
    for level in ("doc", "sent"):
        for i, r in enumerate(records(root / STAGE / f"g5/iterater_human_{level}_test.json")):
            if level == "sent":
                a, b, intents = r["before_sent"], r["after_sent"], {r["labels"]}
            else:
                a, b = r["before_revision"], r["after_revision"]
                intents = {act.get("major_intent") for act in r["edit_actions"]}
            selected = INTENTS & intents
            if a and b and selected:
                rows.append(case("IteraTeR", f"{level}/{i}", a, {"before": a, "after": b}, intents=selected))
    return rows


def toefl(root):
    def load(group):
        return records(root / STAGE / f"g4/liang_bias__Human_Data__TOEFL_{group}_91__data.json")
    def normalize(t):
        return " ".join(re.findall(r"\w+", t.casefold()))
    originals = [r["document"] for r in load("real")]
    index = [normalize(t) for t in originals]
    paired = {}
    for r in load("gpt4polished"):
        prompt = normalize(r["prompt"])
        matches = [i for i, t in enumerate(index) if t in prompt]
        available = [i for i in matches if i not in paired]
        if not available or len({index[i] for i in matches}) != 1:
            raise ValueError("Ambiguous TOEFL source in editing prompt")
        paired[available[0]] = r["document"]
    return [case("TOEFL", i, t, {"human": t, "polished": paired[i]}, "EconSoc") for i, t in enumerate(originals)]


def score_arm(env, model, row, text):
    cadence = importlib.import_module("sciedit_env.gate1_cadence")
    extract = importlib.import_module("sciedit_env.features_fast").extract_features
    anchors = importlib.import_module("sciedit_env.gate0_invariants").extract_invariants
    d, source = row["discipline"], row["source"]
    a, b = extract(source), extract(text)
    distance = cadence.cadence(b.vector, d)[0]
    reward = env.score_passage(source, text, d)
    x, y = anchors(source), anchors(text)
    result = dict(sent_len_iqr=b.vector[1], delta_iqr=b.vector[1]-a.vector[1], distance=distance,
                  delta_distance=distance-cadence.cadence(a.vector, d)[0], short_sent_le16_share=b.vector[0],
                  buzz_per_1k=1000*b.buzz_count/max(1,len(b.words)), gate0_pass=reward["gate0_pass"],
                  anchors_preserved=all(x[k]==y[k] for k in ("numbers","units","statistics","citations")),
                  arm3_reward=reward["reward"], failure_reasons=reward["failure_reasons"])
    if any(model.rhythm.split_sentences(line) for line in text.splitlines()):
        result.update(model.score(text, d, row["section_role"]))
    else:
        result.update(v22_probability=None, flagged_1pct_fpr=None, flagged_5pct_fpr=None, n_sentences=0)
    return result


def load_edits(paths, rows):
    expected = {r["id"] for r in rows}
    result = defaultdict(dict)
    for path in paths:
        for r in records(path):
            arm = {"arm3": "sciedit_arm3_edits"}.get(r["arm"], r["arm"])
            if r["id"] in result[arm] or r["id"] not in expected or not r["rewrite"].strip():
                raise ValueError("Duplicate, unknown or empty candidate")
            result[arm][r["id"]] = r["rewrite"]
    if any(set(values) != expected for values in result.values()):
        raise ValueError("Incomplete editor cohort")
    return result


def write_rows(path, rows):
    from tempfile import NamedTemporaryFile
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            handle.close()
            tmp.replace(path)
        finally:
            handle.close()
            tmp.unlink(missing_ok=True)


def prompts(rows):
    for row in rows:
        prompt = {k: row[k] for k in ("id", "source", "discipline", "section_role", "dataset")}
        if row["dataset"] == "ParaRev":
            prompt.update(license="CC-BY-NC-SA-4.0", mode=LICENSE_FIREWALL)
        yield prompt


def replay(root):
    cache = json.loads(Path(__file__).with_name("toefl_frozen_components.json").read_bytes())
    for name, digest in cache["checksums"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen component reference mismatch: {name}")
    spec = importlib.util.spec_from_file_location("reference_router",root/V22/"v22_router_and_cusum.py")
    router = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(router)
    params = router.load_parameters(root/V22/"prose_shield_v22_router.json")
    def score(text):
        c = cache["scores"][hashlib.sha256(text.encode()).hexdigest()]
        p = router.route_probability(c["n"],c["wild"],c["scalar"],c["stack"],c["stack_probability"],params)
        return dict(n_sentences=c["n"],v22_probability=p,**{
            f"flagged_{pct}pct_fpr":p>router.cutoff(c["n"],params,pct) if c["n"]>=4 else None for pct in (1,5)})
    return score, lambda n,pct: router.cutoff(n,params,pct)


def dry_run(root):
    start = perf_counter()
    import pandas as pd
    score, cutoff = replay(root)
    sys.path.insert(0, str(root/"engineering_suite"))
    from prose_shield.rhythm_features import split_sentences
    rows = toefl(root)
    groups = {key: [score(r["arms"][key]) for r in rows] for key in ("human", "polished")}
    rates = {}
    for key, scores in groups.items():
        rates[key] = {}
        for pct in (1, 5):
            valid = [s[f"flagged_{pct}pct_fpr"] for s in scores if s["n_sentences"] >= 4]
            # Reproduce the published all-essay convention separately from calibrated flags.
            flagged = sum(s["v22_probability"] > cutoff(max(4,s["n_sentences"]),pct)
                          for s in scores)
            rates[key][str(pct)] = dict(flagged=flagged, total=len(scores), calibrated_n=len(valid),
                                        calibrated_flagged=sum(valid))
    if len(rows)!=91 or any(r["flagged"] for r in rates["human"].values()):
        raise ValueError("TOEFL reference replication failed")
    metrics = pd.read_parquet(root / V22 / "beemo_5way_quintuplets_metrics.parquet", filters=[("editing_prompt","=","P1")])
    raw = pd.read_parquet(root / STAGE / "g5/beemo_expert_edits.parquet", columns=["id","model_output"])
    wide = metrics.pivot(index="quintuplet_id",columns="arm",values="sent_len_iqr")
    means = wide.mean().to_dict()
    if wide.isna().any().any() or not set(wide.index)<=set(raw.id) or abs(means["human_edits"]-means["model_output"])>.25 or means["gpt-4o_edits"]>=means["model_output"]-1:
        raise ValueError("Beemo reference replication failed")
    revisions = iterater(root)
    para = pararev(root, LICENSE_FIREWALL, split_sentences)
    if not revisions or len(para)!=397:
        raise ValueError("Incomplete revision cohorts")
    diagnostics = metrics.groupby("arm")[["d_maha","short_le16_share"]].mean().to_dict("index")
    return dict(beemo_reference_means=diagnostics, toefl_method="text-digest-matched frozen component replay", toefl=rates, beemo_p1_n=len(wide), beemo_mean_iqr=means, iterater_n=len(revisions),
                pararev_n=len(para), elapsed_seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper7-root", type=Path, default=REFERENCE)
    parser.add_argument("--dry-run-validate", action="store_true")
    parser.add_argument("--export-prompts", type=Path)
    parser.add_argument("--edits", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Maximum pairs per benchmark")
    parser.add_argument("--editing-prompt", choices=("P1","P2","P3"), default="P1")
    parser.add_argument("--mode", default=LICENSE_FIREWALL)
    args = parser.parse_args()
    require_heldout(args.mode)
    if args.dry_run_validate:
        print(json.dumps(dry_run(args.paper7_root)))
        return
    if not (args.export_prompts or args.output):
        parser.error("Choose a prompt export or an evaluation output")
    model = detector(args.paper7_root)
    sets = (beemo(args.paper7_root,args.editing_prompt)[0], iterater(args.paper7_root), toefl(args.paper7_root),
            pararev(args.paper7_root,args.mode,model.rhythm.split_sentences))
    rows = [r for cohort in sets for r in cohort[:args.limit]]
    if args.export_prompts:
        write_rows(args.export_prompts, prompts(rows))
    if args.output:
        edits = load_edits(args.edits, rows)
        env = importlib.import_module("sciedit_env").SciEditEnv()
        def scored():
            for row in rows:
                arms = dict(row["arms"])
                for name, values in edits.items():
                    if name in arms:
                        raise ValueError("Editor name shadows a reference arm")
                    arms[name] = values[row["id"]]
                for name, text in arms.items():
                    yield dict(id=row["id"],dataset=row["dataset"],arm=name,intents=row["intents"],
                               **score_arm(env,model,row,text))
        write_rows(args.output, scored())
        summary = defaultdict(lambda: defaultdict(list))
        with args.output.open(encoding="utf8") as stream:
            for row in map(json.loads,stream):
                for intent in ["all", *row["intents"]]:
                    group = summary["/".join((row["dataset"], intent, row["arm"]))]
                    for key in ("gate0_pass","anchors_preserved","arm3_reward","distance","delta_distance",
                                "sent_len_iqr","delta_iqr","short_sent_le16_share","buzz_per_1k",
                                "v22_probability","flagged_1pct_fpr","flagged_5pct_fpr"):
                        if row[key] is not None:
                            group[key].append(row[key])
        print(json.dumps({k:{m:dict(n=len(v),mean=fmean(v)) for m,v in group.items()}
                          for k,group in summary.items()}))


if __name__ == "__main__":
    main()
