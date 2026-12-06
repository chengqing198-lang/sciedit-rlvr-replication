"""Shared schema, atomic Drive writes and cloud-only model initialization."""
import gzip
import hashlib
import importlib
import json
import io
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from validation_directory import MemPath

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODEL = "Qwen/Qwen2.5-7B-Instruct"
DRIVE = Path("./artifacts")
AUTHOR = {"author":"Chenchen Wang","orcid":"0009-0005-4884-3861",
          "corresponding_email":"wangchengzhi22@mails.ucas.ac.cn"}
gate0 = importlib.import_module("sciedit_env.gate0_invariants")
profiles = importlib.import_module("sciedit_env.gate1_cadence").profiles
nli = importlib.import_module("sciedit_env.nli_gate")
cloud_gpu = nli.require_cloud_gpu
large_memory_worker = nli.large_memory_worker


def enable_worker(args):
    if args.dgx_spark:
        os.environ["PAPER8_DGX_SPARK"] = "1"


def finite_json(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj,dict):
        return {k:finite_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [finite_json(v) for v in obj]
    return obj


def atomic_text(path, text):
    if isinstance(path, MemPath):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile("w",encoding="utf8",dir=path.parent,delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path,obj):
    atomic_text(path,json.dumps(finite_json(obj),ensure_ascii=False,allow_nan=False,indent=2)+"\n")


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def read_rows(path):
    if isinstance(path, MemPath):
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        stream = io.StringIO(data.decode("utf-8-sig"))
    else:
        opener = gzip.open if Path(path).suffix == ".gz" else open
        stream = opener(path,"rt",encoding="utf-8-sig")
    with stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def gold_row(row,split):
    def field(*names):
        return next((row[k].strip() for k in names if isinstance(row.get(k),str) and row[k].strip()),None)
    text = field("gold_text","gold_passage","passage_text","text","passage")
    d = field("discipline","domain")
    journal = field("journal_code","journal_id","journal")
    if not text or d not in profiles() or not journal or row.get("split",split) != split:
        raise ValueError(f"Invalid gold passage fields or split ({split})")
    return dict(passage_id=field("passage_id","id") or digest([journal,text]),
                gold_text=text,discipline=d,journal_code=journal,split=split)


TIERS = ("auto","elite_12k","core_3600")
ELITE_GOLD = {"train":"sft_elite_gold_20k.jsonl.gz","val":"sft_elite_val_2000.jsonl.gz"}


def dataset_tier(directory, tier="auto"):
    if tier not in TIERS:
        raise ValueError("Unknown dataset tier")
    if tier == "auto":
        tier = "elite_12k" if any((directory/name).exists() for name in ELITE_GOLD.values()) else "core_3600"
    return tier


def gold_files(directory,tier):
    elite = dataset_tier(directory,tier) == "elite_12k"
    return {s:directory/(name if elite else f"gold_passages_{s}.jsonl.gz") for s,name in ELITE_GOLD.items()}


def stratified_cap(rows, limit, seed=20261204):
    rows = list(rows)
    if limit is None or limit <= 0 or len(rows) <= limit:
        return rows
    groups = {}
    for idx, row in enumerate(rows):
        disc = row.get("discipline") or "Other"
        rid = str(row.get("passage_id") or row.get("id") or idx)
        order = hashlib.sha256(f"{seed}|{disc}|{rid}".encode("utf8")).hexdigest()
        groups.setdefault(disc, []).append((order, idx, row))
    keys = sorted(groups)
    for disc in keys:
        groups[disc].sort(key=lambda item: (item[0], item[1]))
    quotas = {disc: 0 for disc in keys}
    remaining = limit
    active = list(keys)
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active = []
        for disc in active:
            if remaining <= 0:
                break
            room = len(groups[disc]) - quotas[disc]
            take = min(room, share, remaining)
            quotas[disc] += take
            remaining -= take
            if quotas[disc] < len(groups[disc]):
                next_active.append(disc)
        active = next_active
    selected = []
    for disc in keys:
        selected.extend(item[2] for item in groups[disc][:quotas[disc]])
    return selected


def editing_prompt(text):
    return [{"role":"user","content":"Edit this scientific passage for clear discourse and natural "
             "sentence rhythm. Preserve every claim, quantity, unit, statistical relation and citation. "
             "Return only the edited passage.\n\n"+text}]


def load_model():
    torch = cloud_gpu()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa",device_map={"":"cuda:0"})
    return model,tok
