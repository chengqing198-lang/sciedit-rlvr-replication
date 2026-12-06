"""Build the ten publication tables from the frozen run on a local CPU."""
import ast
import csv
import gzip
import hashlib
import importlib
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

PUB = Path(__file__).resolve().parents[1]
ROOT = PUB
RUN = ROOT / "analysis_inputs"
OUT = PUB / "tables"
sys.path.insert(0, str(ROOT))
SciEditEnv = importlib.import_module("sciedit_env").SciEditEnv
SEED, REPS = 20261206, 2000
AUTHOR = dict(author="Chenchen Wang", orcid="0009-0005-4884-3861",
              email="wangchengzhi22@mails.ucas.ac.cn")
NAMES = ("table1_blind_1800_ablation", "table2_cross_scale_synthesis",
         "tableS1_discipline_calibration_profiles", "tableS2_hardware_and_training_telemetry",
         "tableS3_blind_1800_by_discipline_and_section", "tableS4_external_4cohorts_full_matrix",
         "tableS5_hybrid_cusum_splice_ablation", "tableS6_track2_8papers_paired_comparison",
         "tableS7_mechanistic_3layer_probing", "tableS8_layerwise_drift_and_steering")
ARMS = ("arm1", "arm2", "arm3")
MODES = ("global", "isolated_paragraph")
DETECTOR = ("v22_probability", "uniform_probability", "flagged_1pct_fpr", "flagged_5pct_fpr")
BLIND = ("gate0_pass_rate", "mean_reward", "mahalanobis_distance", "delta_mahalanobis",
         "sent_len_iqr", "delta_iqr", "dag_reward", "buzz_count", *DETECTOR)
inputs = {}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(path):
    inputs[path.relative_to(ROOT).as_posix()] = digest(path)
    return path


def read_json(path):
    return json.loads(record(path).read_bytes())


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(record(path), "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=12)
def draws(n):
    return np.random.default_rng(SEED).integers(0, n, (REPS, n), dtype=np.int32)


def summary(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n_valid=0, estimate=None, ci_low=None, ci_high=None)
    lo, hi = np.quantile(a[draws(len(a))].mean(axis=1), [.025, .975])
    return dict(n_valid=len(a), estimate=a.mean(), ci_low=lo, ci_high=hi)


def paired(left, right):
    a, b = left.align(right, join="inner")
    mask = a.notna() & b.notna()
    d = (a[mask].astype(float) - b[mask].astype(float)).to_numpy()
    p = None
    if len(d):
        p = wilcoxon(d, alternative="two-sided").pvalue if np.any(d) else 1.
    return dict(**summary(d), p_wilcoxon=p)


def make_blind():
    with gzip.open(RUN/"blind_features.json.gz", "rt", encoding="utf8") as stream:
        return pd.DataFrame(json.load(stream))


R = RUN


def blind_tables(data):
    t1, s3 = [], []
    published = read_json(R / "EMPIRICAL_SUMMARY_METRICS.json")["track1_blind_1800"]
    for cohort in ("all", "unseen", "counterfactual"):
        frame = data if cohort == "all" else data[data.dataset == cohort]
        groups = {arm:g.set_index("id").sort_index() for arm,g in frame.groupby("system")}
        for arm, group in groups.items():
            for k in BLIND:
                s = summary(group[k])
                old = published[arm][cohort][k]
                require((old is None and s["n_valid"] == 0) or
                        (old is not None and abs(old-s["estimate"]) < .000051), f"Summary differs: {arm} {cohort} {k} {s} {old}")
                row = dict(cohort=cohort, system=arm, n=len(group), metric=k, **s)
                if arm == "arm3":
                    for ref in ARMS[:2]:
                        row.update({f"vs_{ref}_{name}":v for name,v in paired(group[k],groups[ref][k]).items()})
                if cohort == "all":
                    x, y = [group.loc[group.dataset == label,k].dropna().astype(float) for label in ("unseen","counterfactual")]
                    if len(x) and len(y):
                        row["unseen_vs_counterfactual_p_mannwhitney"] = mannwhitneyu(x,y,alternative="two-sided").pvalue
                t1.append(row)
    for (dataset, disc, role, arm), g in data.groupby(["dataset","discipline","section_role","system"]):
        for k in BLIND:
            s3.append(dict(cohort=dataset, discipline=disc, section_role=role, system=arm,
                           n=len(g), metric=k, **summary(g[k])))
    return t1, s3


def score_matrix(stem, expected):
    data = pd.DataFrame(rows(R / (stem + "_scores.jsonl"))).rename(columns={"arm":"system"})
    if "dataset" not in data:
        data["dataset"] = "Hybrid CUSUM"
    omit = {"system","id","dataset","paper_id","intents","failure_reasons","route_branch"}
    metrics = sorted(set(data) - omit)
    result = []
    require(set(data.dataset) == set(expected), stem)
    for cohort, g in data.groupby("dataset"):
        groups = {a:f.set_index("id").sort_index() for a,f in g.groupby("system")}
        require(all(f.index.is_unique for f in groups.values()), f"Repeated evaluation ID in {cohort}")
        arm3 = groups["sciedit_arm3_edits"]
        require((len(groups),len(arm3)) == expected[cohort], cohort)
        for arm, f in groups.items():
            require(f.index.equals(arm3.index), f"Unpaired {cohort} {arm}")
            for k in metrics:
                row = dict(cohort=cohort, system=arm, n=len(f), metric=k, **summary(f[k]))
                if arm != "sciedit_arm3_edits":
                    row.update({f"arm3_minus_system_{name}":v for name,v in paired(arm3[k],f[k]).items()})
                result.append(row)
    return result



def calibration():
    profile = read_json(ROOT / "sciedit_env/calibration_profiles.json")
    require(len(profile["domains"]) == 6, "Disciplines")
    result = []
    for disc, d in profile["domains"].items():
        centers = dict(zip(profile["features"], d["center"], strict=True))
        for k in dict.fromkeys([*centers, *d["corridors"]]):
            lo, hi = d["corridors"].get(k, [None,None])
            result.append(dict(discipline=disc, feature=k, center=centers.get(k), corridor_low=lo,
                               corridor_high=hi, tau_d=d["tau_d"]))
    return result


def track_tables():
    papers, peaks, baselines = {}, [], {}
    for mode in MODES:
        folder = R / "track2" / mode
        manifest = read_json(folder / "manifest.json")
        for name in manifest["papers"]:
            v = read_json(folder / name)
            identity, trace, metrics = v["identity"], v["trace"], v["metrics"]
            pid = identity["paper_id"]
            require(identity["mode"] == mode and v["status"] == "complete", name)
            fingerprint = (identity["manuscript_sha256"], v["source_tokens"], tuple(t["paragraph"] for t in trace),
                           metrics["source"])
            require(baselines.setdefault(pid,fingerprint) == fingerprint, f"Source mismatch {pid}")
            old, new = (metrics[k]["macro"]["full_order_inter_block_continuity"]["mean_cosine_adj_15"]
                        for k in ("source","rewritten"))
            score = metrics["rewritten"]["paper_mean"]
            row = dict(source_tokens=v["source_tokens"], paragraphs=len(trace),
                       first_attempt_accept=np.mean([t["attempts"] == 1 and not t["fallback"] for t in trace]),
                       final_accept=np.mean([not t["fallback"] for t in trace]),
                       anchor_conservation_rate=score["anchor_conservation_rate"], full_order_cosine_15=new,
                       source_full_order_cosine_15=old, delta_cosine_15=new-old, dag_sink_in=score["dag_sink_in"],
                       hollow_tail_rate=score["hollow_tail_rate"], mahalanobis_distance=score["mahalanobis_distance"],
                       macro_v22_prob=metrics["rewritten"]["macro"]["v22_probability"],
                       peak_cuda_gib=v["peak_cuda_bytes"] / 2**30)
            require((pid, mode) not in papers, pid)
            papers[pid,mode] = row
            peaks.append(dict(stage="Track {}".format(2), event=mode, paper_id=pid, metric="peak_cuda_bytes",
                              value=v["peak_cuda_bytes"], unit="bytes", source=f"track2/{mode}/{name}"))
    ids = sorted(baselines)
    require(len(ids)==8 and len(papers)==16 and sum(papers[p,MODES[0]]["paragraphs"] for p in ids)==462, "Document comparison")
    s6 = []
    for k in next(iter(papers.values())):
        matrix = np.array([[papers[p,m][k] for m in MODES] for p in ids])
        weights = np.array([papers[p,MODES[0]]["paragraphs"] for p in ids])
        for pid,(a,b) in zip(ids,matrix):
            s6.append(dict(paper_id=pid, n_papers=1, metric=k, global_value=a, isolated_paragraph_value=b,
                           global_minus_isolated=a-b, aggregation="per paper"))
        inds = draws(len(ids))
        reducer = "paper mean"
        def pool(ix):
            vals = matrix[ix]
            if k in ("source_tokens","paragraphs"):
                return vals.sum(axis=-2)
            if k == "peak_cuda_gib":
                return vals.max(axis=-2)
            if k in ("first_attempt_accept","final_accept"):
                w = weights[ix]
                return (vals * w[...,None]).sum(axis=-2) / w.sum(axis=-1)[...,None]
            return vals.mean(axis=-2)
        if k in ("source_tokens","paragraphs"):
            reducer = "sum"
        elif k == "peak_cuda_gib":
            reducer = "maximum"
        elif k in ("first_attempt_accept","final_accept"):
            reducer = "paragraph-weighted rate"
        a,b = pool(np.arange(len(ids)))
        boots = pool(inds)
        lo,hi = np.quantile(boots,[.025,.975],axis=0)
        dlo,dhi = np.quantile(boots[:,0]-boots[:,1],[.025,.975])
        p = paired(pd.Series(matrix[:,0]),pd.Series(matrix[:,1]))["p_wilcoxon"]
        s6.append(dict(paper_id="pooled",n_papers=8,metric=k,global_value=a,isolated_paragraph_value=b,
                       global_ci_low=lo[0],global_ci_high=hi[0],isolated_paragraph_ci_low=lo[1],
                       isolated_paragraph_ci_high=hi[1], global_minus_isolated=a-b,ci_low=dlo,ci_high=dhi,
                       p_wilcoxon_paper_pairs=p,aggregation=reducer))
    return s6, peaks


def telemetry(peaks):
    out = []
    def add(stage,event,metric,value,source,unit="",step=None):
        out.append(dict(stage=stage,event=event,step=step,metric=metric,value=value,unit=unit,source=source))
    source = "drafts/draft_receipt.json"
    draft = read_json(R/source)
    for split,r in draft["splits"].items():
        for k in ("accepted","rejected"):
            add("drafts",split,k,r[k],source,"passages")
        add("drafts",split,"shards",len(r["shards"]),source)
    for k,v in draft["config"].items():
        if k != "prompt":
            add("drafts","configuration",k,v,source)
    stages = ("sft", *ARMS)
    for stage in stages:
        source = f"training/{stage}/training_receipt.json"
        receipt = read_json(R/source)
        for k in ("steps","status","device"):
            add(stage,"receipt",k,receipt[k],source)
        for k,v in receipt["identity"].items():
            if v is not None and k not in ("steps","data","validation","warmup"):
                add(stage,"configuration",k,v,source)
    log = record(R/"run.log").read_text(encoding="utf-8").splitlines()
    for k,v in json.loads(log[0])["device"].items():
        add("hardware","preflight",k,".".join(map(str,v)) if isinstance(v,list) else v,"run.log",
            "GiB" if k.endswith("_gib") else "")
    i, step, prev_elapsed = 0, 0, 0
    for line in log:
        if i == len(stages):
            break
        stage = stages[i]
        progress = re.search(r"\|\s*(\d+)/100\s+\[([\d:]+)<",line)
        if progress and int(progress[1]) == step+1:
            elapsed = 0
            for v in progress[2].split(":"):
                elapsed = elapsed*60 + int(v)
            step += 1
            add(stage,"step timing","elapsed_seconds",elapsed,"run.log","s",step)
            add(stage,"step timing","step_seconds",elapsed-prev_elapsed,"run.log","s",step)
            prev_elapsed = elapsed
        if line.startswith(("{'eval_loss'", "{'train_runtime'", "{'loss'")):
            values = ast.literal_eval(line)
            event = "validation" if "eval_loss" in values else "training" if "train_runtime" in values else "step metrics"
            for k,v in values.items():
                add(stage,event,k,v,"run.log","s" if k.endswith("_runtime") else "",step)
            if event == "training":
                require(step == 100, f"Incomplete step timing {stage}: {step}")
                i, step, prev_elapsed = i+1, 0, 0
    require(i == 4 and sum(r["metric"]=="eval_runtime" for r in out)==4, "Missing runtimes")
    return out + peaks


def probes():
    d = R / "track2/probing"
    m = read_json(d / "both_manifest.json")
    s7, s8 = [], []
    for fam in ("Arm1","Arm3"):
        drift = m["terminal_representation_drift"][fam]
        require(set(map(int,drift)) == set(range(28)), fam)
        for layer in range(28):
            s8.append(dict(analysis="drift", family=fam, reference="Base", layer=layer, **drift[str(layer)]))
    for fam in ("Qwen4","Base","Arm1","Arm3"):
        r = read_json(d / m["reports"][fam])
        obs = r["observations"]
        require(len(obs)==12 and len({(o["paper_id"],o["source"],o["condition"]) for o in obs})==12, fam)
        for prompt in ("standard","lexical_ban","structural"):
            group = [o for o in obs if o["condition"]==prompt]
            ids = sorted({o["paper_id"] for o in group})
            require(len(group)==4 and len(ids)==2, prompt)
            for level in ("l1","l2","l3"):
                keys = sorted({k for o in group for lay in o[level].values() for k,v in lay.items()
                               if v is None or isinstance(v,(int,float))})
                if not keys:
                    keys = ["temporal_variance"]
                for k in keys:
                    records = []
                    for o in group:
                        scalars = [lay[k] for lay in o[level].values() if lay.get(k) is not None]
                        if scalars:
                            records.append((o["paper_id"],np.mean(scalars)))
                    by_paper = [np.mean([v for p,v in records if p==pid]) for pid in ids if any(p==pid for p,v in records)]
                    s7.append(dict(family=fam,prompt=prompt,level=level.upper(),metric=k,
                                   observations_per_family=len(obs),observations_per_prompt=len(group),
                                   contributing_observations=len(records),unique_papers=len(ids),**summary(by_paper)))
        for case in r["interventions"]:
            require(sorted(x["alpha"] for x in case["sweep"])==[-1,0,1,2], fam)
            for s in case["sweep"]:
                s8.append(dict(analysis="steering", family=fam, layer=r["steering_layer"], sigma=r["steering_sigma"],
                               paper_id=case["paper_id"], pair_id=case["pair_id"], alpha=s["alpha"],
                               dag_sink_in=s["dag_sink_in"], gate0_pass_rate=int(s["gate0_pass"]),
                               hollow_tail_rate=int(s["hollow_tail"]), empty_completion=int(s["empty_completion"])))
    return s7,s8


def synthesis(ext,hyb,track):
    chosen = {"gate0_pass","anchors_preserved","delta_distance","delta_iqr","v22_probability",
              "human_prefix_preservation","cusum_peak_reduction","prefix_anchors_preserved","gate0_pass_rate"}
    out = [{k:r[k] for k in ("cohort","system","n","metric","n_valid","estimate","ci_low","ci_high")}
           for r in ext+hyb if r["metric"] in chosen]
    for r in track:
        if r["paper_id"] == "pooled":
            for mode in MODES:
                out.append(dict(cohort="Track {} Full-Paper".format(2),system=mode,n=8,paragraphs=462,metric=r["metric"],
                                n_valid=8,estimate=r[mode+"_value"],ci_low=r[mode+"_ci_low"],ci_high=r[mode+"_ci_high"]))
    return out


def main():
    audit = json.loads((OUT/"TABLES_AUDIT_RECEIPT.json").read_bytes())
    t1,s3 = blind_tables(make_blind())
    print("Matched blind summaries", flush=True)
    ext = score_matrix("external",{"Beemo":(9,120),"TOEFL":(6,91),"IteraTeR":(6,120),"ParaRev":(6,120)})
    hyb = score_matrix("hybrid",{"Hybrid CUSUM":(4,120)})
    track,peaks = track_tables()
    s7,s8 = probes()
    tables = (t1,synthesis(ext,hyb,track),calibration(),telemetry(peaks),s3,ext,hyb,track,s7,s8)
    OUT.mkdir(parents=True,exist_ok=True)
    audits = {}
    for stem,records in zip(NAMES,tables,strict=True):
        p = OUT/(stem+".csv")
        df = pd.DataFrame(records)
        payload = df.to_csv(index=False,lineterminator="\n",float_format="%.15g").encode("utf8")
        require(hashlib.sha256(payload).hexdigest() == audit["tables"][p.name]["sha256"], f"Reconstruction mismatch for {p.name}")
        if not p.exists() or p.read_bytes() != payload:
            p.write_bytes(payload)
        with p.open(encoding="utf8",newline="") as f:
            parsed = csv.reader(f)
            columns = len(next(parsed))
            lengths = [len(row) for row in parsed]
        require(len(lengths)==len(df) and set(lengths)=={columns}, p)
        audits[p.name] = dict(rows=len(df),columns=columns,sha256=digest(p))
    require(audits == audit["tables"], "Recomputed CSVs differ from the frozen receipt")
    print("Wrote and audited ten tables", flush=True)


if __name__ == "__main__":
    main()


