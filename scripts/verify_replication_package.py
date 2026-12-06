"""Validate the offline replication distribution without loading model weights."""
import ast
import csv
import gzip
import io
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from zipfile import ZipFile
from xml.etree import ElementTree as ET

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
import pymupdf
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
from release_policy import BANNED
PATTERN = re.compile(BANNED.pattern.decode("utf8") + r"|\bW[S][1-4]\b|\bSta[g]e\s*[- ]?\s*[1-5]\b|\bTra[c]k\s+[- ]?\s*[12]\b", re.I)

def require(ok, message):
    if not ok:raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def scan_file(path):
    suffix=path.suffix.lower()
    if suffix==".pdf":
        with pymupdf.open(path) as doc:
            chunks=[json.dumps(doc.metadata),doc.get_xml_metadata(),str(doc.get_toc())]+[p.get_text() for p in doc]
    elif suffix==".docx":
        with ZipFile(path) as z:
            chunks=[]
            for member in z.namelist():
                if member.endswith((".xml",".rels")):
                    content=z.read(member).decode()
                    chunks.extend([content,"".join(ET.fromstring(content).itertext())])
    elif suffix in {".md",".json",".py",".cff",".sh",".txt"}:
        chunks=[path.read_text("utf-8-sig")]
    elif suffix in {".gz", ".zip", ".jsonl", ".csv", ".log"}:
        def inspect(name, payload):
            require(not BANNED.search(name.encode("utf8")) and not BANNED.search(payload), "Restricted content in "+name)
            if name.endswith(".gz"):
                inspect(name[:-3], gzip.decompress(payload))
            elif name.endswith(".zip"):
                with ZipFile(io.BytesIO(payload)) as archive:
                    for entry in archive.namelist():
                        inspect(entry, archive.read(entry))
        inspect(path.name, path.read_bytes())
        return True
    else:return False
    for chunk in chunks:
        hit=PATTERN.search(chunk)
        require(hit is None,"Restricted publication text in "+path.name)
    return True

def run():
    start=time.perf_counter()
    sys.path.insert(0,str(ROOT))
    from sciedit_env import SciEditEnv
    env=SciEditEnv()
    source=("Sensors recorded 12 mg of sediment from the river basin [3]. "
            "Winter samples contained a smaller fraction of fine sediment. "
            "The basin retained fine sediment along its northern bank.")
    for discipline in ("EcoEnv","BioMed"):
        ref=env.score_passage(source,source,discipline)
        require(ref["gate0_pass"] and ref==env.score_passage(source,source,discipline),"Determinism")
        require(ref["discourse"]["dag_sink_in"]>0,"Entity recurrence")
        for old,new in [("12","13"),("mg","kg"),("[3]","[4]")]:
            v=env.score_passage(source,source.replace(old,new),discipline)
            require(v["reward"]==-1 and not v["gate0_pass"],"Anchor mutation")
    audit=json.loads((ROOT/"tables/TABLES_AUDIT_RECEIPT.json").read_bytes())
    require(set(audit["tables"])=={p.name for p in (ROOT/"tables").glob("*.csv")} and len(audit["tables"])==10,"Table inventory")
    for name,entry in audit["tables"].items():
        path=ROOT/"tables"/name
        require(sha(path)==entry["sha256"],name)
        with path.open(encoding="utf8",newline="") as stream:
            rows=csv.reader(stream)
            require(len(next(rows))==entry["columns"],name)
            sizes=[len(r) for r in rows]
        require(len(sizes)==entry["rows"] and set(sizes)=={entry["columns"]},name)
    hashes=json.loads((ROOT/"figures/figure_hashes.json").read_bytes())
    require(len(hashes)==12 and set(hashes)=={p.name for p in (ROOT/"figures").iterdir() if p.suffix in (".png",".pdf")},"Figure inventory")
    for name,digest in hashes.items():
        path=ROOT/"figures"/name
        require(sha(path)==digest,name)
        if path.suffix==".pdf":
            with pymupdf.open(path) as doc:
                require(len(doc)==1 and not doc[0].get_images() and bool(doc[0].get_drawings()),name)
                require(abs(doc[0].rect.width*25.4/72-159.20)<0.002,name)
        else:
            with Image.open(path) as im:
                require(im.mode=="RGB" and im.width==3761,name)
                im.verify()
    for path in ROOT.rglob("*"):
        if path.is_file() and ".git" not in path.parts:
            scan_file(path)
            if path.suffix==".py":ast.parse(path.read_text("utf8"),filename=path.name)
    print(f"Elapsed {time.perf_counter()-start:.3f} s")
    print("ALL_REPLICATION_CHECKS_PASS")

if __name__=="__main__":
    run()
