"""Shared provenance, hardware checks and atomic per-paper results."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import importlib
import json
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
verifier = importlib.import_module("sciedit_env")
features = importlib.import_module("sciedit_env.features_fast")
gates = importlib.import_module("sciedit_env.gate0_invariants")
AUTHOR = dict(paper_title=verifier.__title__, sole_author="Chenchen Wang",
              corresponding_author="Chenchen Wang", orcid=verifier.__orcid__, email=verifier.__email__)
MODEL = "unsloth/Qwen4-35B-A3B"
DENSE = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_SUITE = Path(os.environ.get("PAPER7_REFERENCE", ROOT.parent / "paper7_scientific_prose_rhythm")) / "engineering_suite"
FIXTURE_SHA = "f83297615de90572933f3ded24e012602d6831b621cd443cebf37975ea13147d"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf8")


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            staging.unlink(missing_ok=True)
            raise
    try:
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def result_path(directory, identity):
    return directory / (sha(encoded(identity)) + ".jsonl")


def saved_result(path, identity):
    if path.exists():
        result = json.loads(path.read_bytes())
        if result["identity"] != identity or result["status"] != "complete":
            raise ValueError(f"Invalid checkpoint {path}")
        return result


def commit_result(path, identity, **values):
    row = dict(**AUTHOR, status="complete", identity=identity, **values)
    atomic_write(path, encoded(row) + b"\n")
    return row


def hardware_ok(cuda, capability, name, vram, ram):
    return cuda and capability >= 8 and "A100" in name.upper() and vram >= 38 and ram >= 48


def require_host():
    guard = importlib.import_module("sciedit_env.nli_gate")
    torch = guard.require_cloud_gpu()
    if any(os.environ.get(k) == "1" for k in ("PAPER8_DGX_SPARK", "PAPER8_CLOUD_JOB")):
        return
    from google.colab import runtime
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    cuda = torch.cuda.is_available()
    prop = torch.cuda.get_device_properties(0) if cuda else None
    if not hardware_ok(cuda, prop.major if cuda else 0, prop.name if cuda else "",
                       prop.total_memory / 2**30 if cuda else 0, ram):
        runtime.unassign()
        raise RuntimeError("An A100 with at least 38 GiB VRAM and 48 GiB host RAM is required.")
