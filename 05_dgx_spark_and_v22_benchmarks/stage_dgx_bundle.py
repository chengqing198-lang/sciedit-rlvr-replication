"""Stage reproducible Linux sources, frozen post-training weights and benchmark inputs."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tarfile

from dgx_preflight import HERE, MANIFEST, ROOT, REFERENCE, digest
from external_goldmine_eval import STAGE, V22
from hybrid_cusum_eval import SEEDS

ARCHIVE = HERE/"paper8_dgx_spark_code_and_v22.tar.gz"
PROJECT = "paper8_sciedit_rlvr"
PAPER7 = "paper7_scientific_prose_rhythm"
RAW_BEEMO = STAGE/"g5/beemo_expert_edits.parquet"
sys.path.insert(0, str(ROOT / "scripts"))
from release_policy import BANNED


def file_sets(reference):
    code = [ROOT/"01_corpus_builder/jats_passage_parser.py"]
    for folder in ("sciedit_env","03_training_colab","04_qwen4_global_and_mech_interp",HERE.name):
        code.extend((ROOT/folder).glob("*.py"))
    code.extend((ROOT/"sciedit_env").glob("*.json"))
    code.extend((ROOT/"04_qwen4_global_and_mech_interp/fixtures").glob("*.xml.gz"))
    code.extend((HERE/"tests").glob("*.py"))
    code.extend((HERE/"run_dgx_spark_pipeline.sh", HERE/"toefl_frozen_components.json"))
    suite = reference/"engineering_suite"
    frozen = [suite/"prose_shield_v21_tcn_block_attn.pt",suite/"domain_6_calibration.json"]
    frozen.extend(suite/"prose_shield"/(name+".py") for name in
                  ("__init__","model_runtime","network","rhythm_features","dual_scale","documents","tcn_block_attention"))
    frozen.extend(reference/V22/name for name in
                  ("v22_router_and_cusum.py","prose_shield_v22_router.json","beemo_5way_quintuplets_metrics.parquet"))
    frozen.extend(reference/STAGE/"g5"/name for name in ("iterater_human_doc_test.json","iterater_human_sent_test.json",
                                                          "pararev_manual_subset.jsonl"))
    frozen.extend(reference/STAGE/"g4"/f"liang_bias__Human_Data__TOEFL_{group}_91__data.json" for group in ("real","gpt4polished"))
    side_data = sorted([*(ROOT/"data").glob("*.jsonl.gz"),*(ROOT/"data").glob("CORPUS_*RECEIPT.json")])
    originals = [reference/RAW_BEEMO, *(reference/name for name in SEEDS)]
    return code, frozen, side_data, originals


def build(reference):
    code, frozen, data, originals = file_sets(reference)
    files = {PROJECT+"/"+p.relative_to(ROOT).as_posix():p for p in code}
    files.update({PAPER7+"/"+p.relative_to(reference).as_posix():p for p in frozen})
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer,mode="wb",filename="",mtime=0,compresslevel=9) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as archive:
            for name,p in sorted(files.items()):
                blob = p.read_bytes()
                check = gzip.decompress(blob) if name.endswith(".gz") else blob
                if BANNED.search(name.encode()) or BANNED.search(check):
                    raise ValueError(f"Source audit failed: {name}")
                item = tarfile.TarInfo(name)
                item.size, item.mode = len(blob), (0o755 if name.endswith(".sh") else 0o644)
                archive.addfile(item,io.BytesIO(blob))
    sys.path.insert(0,str(ROOT/"04_qwen4_global_and_mech_interp"))
    from extension_common import AUTHOR
    payload = buffer.getvalue()
    hashes = {group:{p.relative_to(base).as_posix():digest(p) for p in sorted(paths)} for group,base,paths in
              (("project",ROOT,code+data),("reference",reference,frozen+originals))}
    side = [PROJECT+"/"+p.relative_to(ROOT).as_posix() for p in data]
    side += [PAPER7+"/"+p.relative_to(reference).as_posix() for p in originals]
    manifest = dict(**AUTHOR,archive_sha256=hashlib.sha256(payload).hexdigest(),archive_bytes=len(payload),
                    archive_members=sorted(files),separate_transfer=side,sha256=hashes)
    manifest["deployment_commands"] = deployment_commands(manifest)
    return payload, manifest


def deployment_commands(manifest):
    folder = PROJECT+"/"+HERE.name+"/"
    transfers = [folder+ARCHIVE.name,folder+MANIFEST.name,*manifest["separate_transfer"]]
    sync = "rsync -aR --partial "+" ".join(map(shlex.quote,transfers))+' "$DGX_HOST:paper8_release/"'
    command = (f"cd paper8_release && echo '{manifest['archive_sha256']}  {folder+ARCHIVE.name}' | sha256sum -c - "
               f"&& tar -xzf {folder+ARCHIVE.name} && MODE=smoke_5min bash {folder}run_dgx_spark_pipeline.sh --tmux")
    return [sync, 'ssh -t "$DGX_HOST" '+shlex.quote(command)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paper7-root",type=Path,default=REFERENCE)
    args = p.parse_args()
    payload, manifest = build(args.paper7_root)
    from extension_common import atomic_write
    atomic_write(ARCHIVE,payload)
    atomic_write(MANIFEST,(json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode())
    print(f"{ARCHIVE.name} {manifest['archive_sha256']}")
    print("From the parent of the two paper directories, with DGX_HOST set to the SSH destination:")
    print(*manifest["deployment_commands"],sep="\n")


if __name__=="__main__":
    main()
