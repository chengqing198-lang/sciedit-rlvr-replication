"""Build the reproducible evaluation bundle and four-cell A100 launcher in memory."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gzip
import io
import json
import zipfile
from pathlib import Path

from extension_common import AUTHOR, HERE, ROOT, atomic_write, encoded, sha

NOTEBOOK = "Launch_Paper8_Qwen4_Global_and_Interp_A100.ipynb"
BUNDLE = "qwen4_interp_bundle.zip"
VERIFIER_FILES = ("heldout_eval.py", "__init__.py", "calibration_profiles.json", "features_fast.py", "gate0_invariants.py",
                  "gate1_cadence.py", "gate2_discourse_dag.py", "lexicon.py", "nli_gate.py", "sciedit_env.py")


def heldout_index():
    existing = HERE / "fixtures/heldout_manifest.jsonl.gz"
    if existing.exists():
        return existing.read_bytes()
    keys = ("paper_id", "discipline", "journal_code", "doi", "pmcid", "tier", "era", "pub_year",
            "pub_date", "xml_sha256", "source_url", "split")
    with gzip.open(ROOT / "data/corpus_3600_paper_manifest.jsonl.gz", "rt", encoding="utf8") as stream:
        rows = [{k: row[k] for k in keys} for row in map(json.loads, stream)
                if row["split"] == "test_unseen_journal" and row["pub_year"] < 2023]
    return gzip.compress(b"".join(encoded(row) + b"\n" for row in rows), mtime=0)


def bundle_bytes():
    files = {str(p.relative_to(ROOT).as_posix()): p.read_bytes() for p in [
        *(ROOT / "sciedit_env" / name for name in VERIFIER_FILES),
        ROOT / "01_corpus_builder/jats_passage_parser.py",
        *HERE.glob("*.py"), *HERE.glob("fixtures/*.xml.gz")]}
    router_root = Path(os.environ.get("PAPER7_V22_DIR", ROOT.parent / "paper7_scientific_prose_rhythm" /
                                     "phase1_scaleup/10_v22_followup_experiments"))
    for name in ("prose_shield_v22_router.json", "v22_router_and_cusum.py"):
        files["v22/" + name] = (router_root / name).read_bytes()
    files[HERE.name + "/fixtures/heldout_manifest.jsonl.gz"] = heldout_index()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, payload in sorted(files.items()):
            item = zipfile.ZipInfo(name, (2022, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


HARDWARE = '''import os, sys
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
from google.colab import runtime

try:
    from pathlib import Path
    import torch
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, ValueError, AttributeError):
        line = next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemTotal:"))
        ram = int(line.split()[1]) / 2**20
    cuda = torch.cuda.is_available()
    major = torch.cuda.get_device_capability()[0] if cuda else 0
    gpu = torch.cuda.get_device_name().upper() if cuda else "CPU"
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else 0
    if not (cuda and major >= 8 and "A100" in gpu and vram >= 38 and ram >= 48):
        raise RuntimeError(f"A100 High-RAM required (38 GiB VRAM, 48 GiB RAM). Found {gpu}, {vram:.1f} GiB VRAM, {ram:.1f} GiB RAM.")
    print(f"{gpu}, {vram:.1f} GiB VRAM, {ram:.1f} GiB RAM")
except BaseException as exc:
    print(f"Hardware warning: {exc}. Releasing the runtime.", flush=True)
    runtime.unassign()
    raise
'''

SETUP = '''if "runtime" not in globals():
    from google.colab import runtime
try:
    import hashlib, json, subprocess, time, traceback, zipfile
    from collections import deque
    from pathlib import Path

    DRIVE_ROOT = Path("./artifacts")
    EXT = DRIVE_ROOT / "qwen4_extension"
    SHA256 = "__DIGEST__"
    WORK = Path("/content/paper8_qwen4") / SHA256
    os.environ["PAPER7_V22_DIR"] = str(WORK / "v22")
    MODULE = WORK / "04_qwen4_global_and_mech_interp"
    LOG = Path("/content/qwen4_setup.log")

    def logged(command):
        with LOG.open("a", encoding="utf8", buffering=1) as handle:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    handle.write(line)
                if process.wait():
                    raise RuntimeError(f"Process exited with {process.returncode}: {command}")

    def record_crash():
        details = traceback.format_exc()
        print(details, flush=True)
        try:
            tail = ""
            if LOG.exists():
                with LOG.open(encoding="utf8", errors="replace") as stream:
                    tail = "".join(deque(stream, maxlen=100))
            (LOG.parent / "crash_report.log").write_text(details + "\\n" + tail, encoding="utf8")
        finally:
            time.sleep(90)

    EXT.mkdir(parents=True, exist_ok=True)
    LOG = EXT / "cloud_run.log"
    archive = EXT / "qwen4_interp_bundle.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Bundle SHA-256 mismatch")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(WORK)
    logged([sys.executable, "-B", "-m", "pip", "install", "--no-compile", "--upgrade",
            "unsloth", "bitsandbytes", "accelerate", "peft", "lxml", "tiktoken"])
    logged([sys.executable, "-B", "-m", "pip", "install", "--no-compile",
            "git+https://github.com/huggingface/transformers.git@58ce8a787d82f3713681921ccd7af29cf2c1d038"])
except BaseException:
    try:
        if "record_crash" in globals():
            record_crash()
    finally:
        runtime.unassign()
    raise
'''

WORKFLOW = '''if "runtime" not in globals():
    from google.colab import runtime
try:
    DATA = DRIVE_ROOT / "data"
    TRAINING = DRIVE_ROOT / "training"
    SUITE = Path(os.environ.get("PAPER7_SUITE", EXT / "engineering_suite"))
    RESULTS = EXT / "results"
    RECEIPT = EXT / "QWEN4_GLOBAL_INTERP_COMPLETE_RECEIPT.json"
    BACKEND = "unsloth"
    PAPER_LIMIT = 18
    PROBE_PAPERS = 12

    def run_experiments():
        sys.path.insert(0, str(MODULE))
        from extension_common import AUTHOR, atomic_write, encoded, sha
        for path in (DATA / "CORPUS_3600_BUILD_RECEIPT.json", DATA / "real_counterfactual_eval_pairs.jsonl.gz",
                     SUITE / "prose_shield_v21_tcn_block_attn.pt", SUITE / "prose_shield/model_runtime.py",
                     TRAINING / "arm1/adapter_config.json", TRAINING / "arm3/adapter_config.json"):
            if not path.is_file():
                raise FileNotFoundError(path)
        common = ["--data", str(DATA), "--suite", str(SUITE), "--output", str(RESULTS)]
        python = [sys.executable, "-B", "-u"]
        manifests = []
        cohorts = []
        for mode in ("global", "isolated_paragraph"):
            command = python + [str(MODULE / "global_fullpaper_eval.py"), "--mode", mode, "--backend", BACKEND,
                                "--originals", str(RESULTS / "originals"), "--fetch-originals"] + common
            logged(command + (["--limit", str(PAPER_LIMIT)] if PAPER_LIMIT else []))
            path = RESULTS / mode / "manifest.json"
            manifest = json.loads(path.read_bytes())
            papers = []
            for name in manifest["papers"]:
                item = json.loads((path.parent / name).read_bytes())
                if item["status"] != "complete" or item["identity"]["mode"] != mode:
                    raise ValueError("Incomplete paper checkpoint")
                papers.append((item["identity"]["paper_id"], item["identity"]["manuscript_sha256"]))
            if not papers:
                raise ValueError("Empty paper manifest")
            cohorts.append(papers)
            manifests.append(path)
        if cohorts[0] != cohorts[1]:
            raise ValueError("Editing arms evaluated different manuscripts")
        logged(python + [str(MODULE / "mech_interp_3layer_probing.py"), "--family", "both", "--training",
                         str(TRAINING), "--papers", str(PROBE_PAPERS)] + common)
        path = RESULTS / "probing/both_manifest.json"
        probes = json.loads(path.read_bytes())
        if set(probes["reports"]) != {"Qwen4", "Base", "Arm1", "Arm3"}:
            raise ValueError("Incomplete checkpoint comparison")
        for name in probes["reports"].values():
            if json.loads((path.parent / name).read_bytes())["status"] != "complete":
                raise ValueError("Incomplete probing report")
        manifests.append(path)
        checks = {str(p.relative_to(EXT)): sha(p.read_bytes()) for p in manifests}
        receipt = dict(**AUTHOR, status="complete", bundle_sha256=SHA256, paper_count=len(cohorts[0]), manifests=checks)
        atomic_write(RECEIPT, encoded(receipt))
        return receipt
except BaseException:
    runtime.unassign()
    raise
'''

RELEASE = '''if "runtime" not in globals():
    from google.colab import runtime
try:
    expected = run_experiments()
    actual = json.loads(RECEIPT.read_bytes())
    if actual != expected or actual["status"] != "complete" or actual["bundle_sha256"] != SHA256:
        raise ValueError("Completion receipt verification failed")
    for name, digest in actual["manifests"].items():
        if hashlib.sha256((EXT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Manifest verification failed for {name}")
    print(f"Verified {RECEIPT}", flush=True)
except BaseException:
    if "record_crash" in globals():
        record_crash()
    raise
finally:
    runtime.unassign()
'''


def notebook_bytes(bundle):
    cells = [dict(id=tag, cell_type="code", execution_count=None, metadata={}, outputs=[],
                  source=source.splitlines(keepends=True)) for tag, source in zip(
                  ("hardware", "setup", "experiments", "release"),
                  (HARDWARE, SETUP.replace("__DIGEST__", sha(bundle)), WORKFLOW, RELEASE))]
    metadata = dict(kernelspec=dict(name="python3", display_name="Python 3"), accelerator="GPU",
                    colab=dict(gpuType="A100", machine_shape="hm"), **AUTHOR)
    return (json.dumps(dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells),
                       ensure_ascii=False, indent=1) + "\n").encode("utf8")


if __name__ == "__main__":
    bundle = bundle_bytes()
    atomic_write(HERE / BUNDLE, bundle)
    atomic_write(HERE / NOTEBOOK, notebook_bytes(bundle))
    print(f"{BUNDLE} {sha(bundle)}")
