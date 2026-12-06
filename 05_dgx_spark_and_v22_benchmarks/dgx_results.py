"""Generate held-out Qwen edits or verify completed scientific outputs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from dgx_preflight import ROOT, MANIFEST, digest
from external_goldmine_eval import records, write_rows


def qwen_edits(prompts, output, model):
    sys.path.insert(0,str(ROOT/"04_qwen4_global_and_mech_interp"))
    from editor_runtime import load_qwen4_global_editor
    from global_fullpaper_eval import INSTRUCTION
    inputs = records(prompts)
    if output.is_file():
        existing = records(output)
        if [(r["id"],r.get("model"),r.get("source_sha256")) for r in existing] == [
                (r["id"],model,hashlib.sha256(r["source"].encode()).hexdigest()) for r in inputs]:
            return
    editor = load_qwen4_global_editor(model,"native_bf16")
    def generate():
        for row in inputs:
            t = row["source"]
            rewrite = editor("",INSTRUCTION+"\n"+t,t,1)
            if not rewrite.strip():
                raise ValueError("Empty editor output")
            yield dict(id=row["id"],dataset=row["dataset"],arm="Qwen4",rewrite=rewrite,model=model,
                       source_sha256=hashlib.sha256(t.encode()).hexdigest())
    write_rows(output,generate())


def complete(out, mode):
    sys.path.insert(0,str(ROOT/"04_qwen4_global_and_mech_interp"))
    from extension_common import AUTHOR, atomic_write, encoded
    files = []
    def receipt(path):
        value = json.loads(path.read_bytes())
        if value["status"] != "complete":
            raise ValueError(f"Incomplete result {path}")
        files.append(path)
        return value
    for name in ("sft","arm1","arm2","arm3"):
        receipt(out/"training"/name/"training_receipt.json")
    files.append(out/"drafts/draft_receipt.json")
    for arm in ("arm1","arm2","arm3"):
        path = out/f"unseen_{arm}_scores.jsonl"
        rows = records(path)
        if not rows or any(r["arm"]!=arm or "v22_probability" not in r for r in rows):
            raise ValueError("Incomplete blind scores")
        files.append(path)
    for dataset in ("external","hybrid"):
        path = out/f"{dataset}_scores.jsonl"
        prompts = {r["id"] for r in records(out/f"{dataset}_prompts.jsonl")}
        if not prompts:
            raise ValueError("Empty benchmark cohort")
        scored = records(path)
        for arm in ("arm1","arm2","sciedit_arm3_edits","Qwen4"):
            keys = [r["id"] for r in scored if r["arm"]==arm]
            if set(keys)!=prompts or len(keys)!=len(prompts):
                raise ValueError(f"Incomplete {dataset} scores for {arm}")
        files.append(path)
    cohorts = []
    for name in ("global","isolated_paragraph"):
        path = out/"track2"/name/"manifest.json"
        cohort = [receipt(path.parent/member)["identity"]["paper_id"] for member in receipt(path)["papers"]]
        cohorts.append(cohort)
    if not cohorts[0] or cohorts[0]!=cohorts[1]:
        raise ValueError("Unmatched manuscript cohorts")
    path = out/"track2/probing/both_manifest.json"
    reports = receipt(path)["reports"]
    if set(reports)!={"Qwen4","Base","Arm1","Arm3"}:
        raise ValueError("Missing probe family")
    for member in reports.values():
        receipt(path.parent/member)
        files.append((path.parent/member).with_suffix(".npz"))
    payload = dict(**AUTHOR,status="complete",mode=mode,papers=len(cohorts[0]),upload_manifest_sha256=digest(MANIFEST),
                   results={p.relative_to(out).as_posix():digest(p) for p in files})
    atomic_write(out/"DGX_SPARK_COMPLETE_RECEIPT.json",encoded(payload))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mode",choices=("smoke_5min","full_overnight"))
    p.add_argument("--model",default="Qwen/Qwen4-35B-A3B")
    args = p.parse_args()
    if args.prompts:
        qwen_edits(args.prompts,args.output,args.model)
    elif args.mode:
        complete(args.output,args.mode)
    else:
        p.error("Choose a benchmark input or a completion mode")
