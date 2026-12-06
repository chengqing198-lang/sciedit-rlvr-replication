"""Build the reproducible Drive upload bundle and four-cell launch notebook."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from textwrap import dedent
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUNDLE = HERE/"paper8_cloud_bundle.zip"
BOOK = HERE/"Launch_Paper8_SciEdit_RLVR_A100_L4.ipynb"

GUARD = '''
import os, sys, warnings
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
from google.colab import runtime
try:
    import torch
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    device = torch.cuda.get_device_name()
    assert any(t == "L4" or t == "A100" or t.startswith("A100-") for t in device.upper().split())
    print("Cloud accelerator", device)
except BaseException:
    warnings.warn("The worker requires a cloud A100 or L4. Releasing this assignment.")
    runtime.unassign()
    raise
'''

SETUP = r'''
import hashlib, json, subprocess, tempfile, time, traceback
from collections import deque
from pathlib import Path
from zipfile import ZipFile

DRIVE_ROOT = Path("./artifacts")
BUNDLE_SHA256 = "__DIGEST__"
log_tail = deque(maxlen=150)
log_path = None

def run_logged(command):
    with log_path.open("a", encoding="utf8", buffering=1) as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log_tail.append(line)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            except BaseException:
                if process.poll() is None:
                    process.kill()
                raise

def prepare_worker():
    global log_path
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = DRIVE_ROOT/"cloud_run.log"
    bundle = DRIVE_ROOT/"paper8_cloud_bundle.zip"
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != BUNDLE_SHA256:
        raise ValueError("Bundle checksum mismatch")
    source = Path(tempfile.mkdtemp(dir="/content", prefix="paper8_"))
    with ZipFile(bundle) as archive:
        for member in archive.namelist():
            if not (source/member).resolve().is_relative_to(source):
                raise ValueError("Invalid archive path")
        archive.extractall(source)
    run_logged([sys.executable, "-m", "pip", "install", "trl==0.23.1", "transformers==4.56.2",
                "accelerate==1.10.1", "peft==0.17.1", "datasets==4.1.1", "sentencepiece", "scikit-learn"])
    return source/"03_training_colab"
'''

RUN = r'''
# Upload the selected data tier and evaluation files to DRIVE_ROOT/data.
DATASET_TIER = "auto"
USE_PRECOMPUTED_PROMPTS = False
MAX_ROWS_PER_SPLIT, MAX_VAL_ROWS, MAX_UNSEEN_EVAL_ROWS, MAX_CF_EVAL_ROWS = 2400, 600, 1200, 600
SFT_STEPS, GRPO_STEPS, MAX_STEP_SECONDS = 100, 100, 120
ENABLE_NLI_GATE = False
DATA = DRIVE_ROOT/"data"
DRAFTS = DRIVE_ROOT/"drafts"
TRAINING = DRIVE_ROOT/"training"

def execute(script_dir):
    python = [sys.executable, "-B", "-u"]
    data_options = ["--input-dir", str(DATA), "--dataset-tier", DATASET_TIER]
    if not USE_PRECOMPUTED_PROMPTS:
        run_logged(python + [str(script_dir/"generate_authentic_llm_drafts.py"),
                   "--output-dir", str(DRAFTS),
                   "--max-rows-per-split", str(MAX_ROWS_PER_SPLIT),
                   "--max-val-rows", str(MAX_VAL_ROWS)] + data_options
                   + (["--enable-nli-gate"] if ENABLE_NLI_GATE else []))
    train = python + [str(script_dir/"train_sft_and_grpo.py"), "--output-dir", str(TRAINING),
                      "--draft-dir", str(DRAFTS), "--sft-steps", str(SFT_STEPS),
                      "--grpo-steps", str(GRPO_STEPS), "--max-step-seconds", str(MAX_STEP_SECONDS)]
    train += data_options + (["--use-precomputed-prompts"] if USE_PRECOMPUTED_PROMPTS else [])
    run_logged(train + ["--stage", "sft"])
    for arm in ("arm1", "arm2", "arm3"):
        extra = ["--enable-nli-gate"] if ENABLE_NLI_GATE and arm == "arm3" else []
        run_logged(train + ["--stage", "grpo", "--arm", arm] + extra)
    evaluations = []
    if (DATA/"real_counterfactual_eval_pairs.jsonl.gz").exists() or (DATA/"sft_elite_gold_20k.jsonl.gz").exists():
        for arm in ("arm1","arm2","arm3"):
            out = TRAINING/arm/"blind_rewrites.jsonl"
            run_logged(python + [str(script_dir/"evaluate_unseen_journals.py"),"--adapter",str(TRAINING/arm),
                       "--max-unseen-rows", str(MAX_UNSEEN_EVAL_ROWS),
                       "--max-counterfactual-rows", str(MAX_CF_EVAL_ROWS),
                       "--output",str(out)] + data_options)
            evaluations.append(str(out.relative_to(TRAINING)))
    stages = {}
    for name in ("sft", "arm1", "arm2", "arm3"):
        saved = json.loads((TRAINING/name/"training_receipt.json").read_text())
        if saved["status"] != "complete" or saved["steps"] != (SFT_STEPS if name == "sft" else GRPO_STEPS):
            raise ValueError("Incomplete training receipt for " + name)
        stages[name] = saved
    record = dict(author="Chenchen Wang", orcid="0009-0005-4884-3861",
                  corresponding_email="wangchengzhi22@mails.ucas.ac.cn",
                  status="complete", bundle_sha256=BUNDLE_SHA256, stages=stages,
                  evaluations=evaluations, drafts={"mode":"precomputed"} if USE_PRECOMPUTED_PROMPTS else
                  json.loads((DRAFTS/"draft_receipt.json").read_text()))
    receipt = DRIVE_ROOT/"PAPER8_CLOUD_COMPLETE_RECEIPT.json"
    temp = receipt.with_suffix(".tmp")
    temp.write_text(json.dumps(record, allow_nan=False, indent=2), encoding="utf8")
    temp.replace(receipt)
    return record
'''

FUSE = r'''
try:
    expected = execute(prepare_worker())
    receipt = DRIVE_ROOT/"PAPER8_CLOUD_COMPLETE_RECEIPT.json"
    if json.loads(receipt.read_text(encoding="utf8")) != expected:
        raise RuntimeError("Completion receipt verification failed")
    print("Verified completion of supervised warmup and all three training arms.")
except BaseException:
    details = traceback.format_exc() + "\n--- Recent process output ---\n" + "".join(log_tail)
    print(details, flush=True)
    try:
        (DRIVE_ROOT/"crash_report.log").write_text(details, encoding="utf8")
    finally:
        time.sleep(90)
    raise
finally:
    runtime.unassign()
'''


def build():
    environment = ROOT/"sciedit_env"
    modules = ("__init__.py","sciedit_env.py","features_fast.py","gate0_invariants.py",
               "gate1_cadence.py","gate2_discourse_dag.py","lexicon.py","nli_gate.py","reward_arms.py")
    assets = ("calibration_profiles.json","proxy_fixture.json")
    scripts = ("validation_directory.py","cloud_common.py","generate_authentic_llm_drafts.py","train_sft_and_grpo.py","evaluate_unseen_journals.py")
    files = sorted([*(environment/name for name in modules+assets),*(HERE/name for name in scripts)])
    buffer = BytesIO()
    with ZipFile(buffer,"w") as archive:
        for path in files:
            entry = ZipInfo(path.relative_to(ROOT).as_posix(),date_time=(2020,1,1,0,0,0))
            entry.create_system = 3
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry,path.read_text(encoding="utf8").encode("utf8"))
    payload = buffer.getvalue()
    BUNDLE.write_bytes(payload)
    checksum = hashlib.sha256(payload).hexdigest()
    ids = ("hardware","prepare","settings","execute")
    sources = (GUARD,SETUP.replace("__DIGEST__",checksum),RUN,FUSE)
    cells = []
    for name,source in zip(ids,sources,strict=True):
        source = dedent(source).strip()+"\n"
        compile(source,name,"exec")
        cells.append(dict(id=name,cell_type="code",execution_count=None,metadata={},outputs=[],
                          source=source.splitlines(keepends=True)))
    doc = dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(
        accelerator="GPU",colab={"gpuType":"A100"},
        kernelspec={"display_name":"Python 3","language":"python","name":"python3"},
        authors=[{"name":"Chenchen Wang","orcid":"0009-0005-4884-3861","email":"wangchengzhi22@mails.ucas.ac.cn"}]))
    BOOK.write_text(json.dumps(doc,ensure_ascii=False,indent=1)+"\n",encoding="utf8",newline="\n")
    assert json.loads(BOOK.read_text(encoding="utf8")) == doc


if __name__ == "__main__":
    build()
