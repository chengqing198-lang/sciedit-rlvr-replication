#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
mode=${MODE:-smoke_5min}
case "$mode" in
  smoke_5min) draft_flags=(--smoke-5min); train_flags=(--smoke-5min); blind_flags=(--max-unseen-rows 3 --max-counterfactual-rows 3)
              ext_flags=(--limit 2); hybrid_flags=(--limit 2); papers=1; probes=2 ;;
  full_overnight) draft_flags=(--batch-size "${DRAFT_BATCH_SIZE:-32}" --max-rows-per-split "${MAX_ROWS_PER_SPLIT:-2400}" --max-val-rows "${MAX_VAL_ROWS:-600}")
                  train_flags=(); blind_flags=(--max-unseen-rows "${MAX_UNSEEN_ROWS:-1200}" --max-counterfactual-rows "${MAX_CF_ROWS:-600}")
                  ext_flags=(${EXT_LIMIT:+--limit "$EXT_LIMIT"}); hybrid_flags=(--limit "${HYBRID_LIMIT:-200}"); papers=${PAPER_LIMIT:-24}; probes=${PROBE_PAPERS:-12} ;;
  *) echo "Unknown MODE: $mode" >&2; exit 2 ;;
esac
if [[ ${1:-} == --tmux ]]; then
  exec tmux new-session -A -s "paper8-$mode" -c "$PWD" "MODE=$mode PYTHON='${PYTHON:-}' PYTHON_TRACK1='${PYTHON_TRACK1:-}' PYTHON_TRACK2='${PYTHON_TRACK2:-}' bash '$here/run_dgx_spark_pipeline.sh'"
fi
export PYTHONDONTWRITEBYTECODE=1 PAPER8_DGX_SPARK=1
if [[ -d "$HOME/paper8_release/.sysroot/usr/include/python3.12" ]]; then
  export CPATH="$HOME/paper8_release/.sysroot/usr/include:$HOME/paper8_release/.sysroot/usr/include/python3.12:$HOME/paper8_release/.sysroot/usr/include/aarch64-linux-gnu/python3.12:${CPATH:-}"
  export C_INCLUDE_PATH="$CPATH"
  export LIBRARY_PATH="$HOME/paper8_release/.sysroot/usr/lib/aarch64-linux-gnu:${LIBRARY_PATH:-}"
fi
export HF_HUB_DISABLE_TELEMETRY=1
export PAPER7_REFERENCE=${PAPER7_REFERENCE:-"$PWD/../paper7_scientific_prose_rhythm"}
export PAPER7_V22_DIR=${PAPER7_V22_DIR:-"$PAPER7_REFERENCE/phase1_scaleup/10_v22_followup_experiments"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
data=${DATA:-"$PWD/data"}
release=$(sha256sum "$here/DGX_SPARK_UPLOAD_MANIFEST.json" | cut -c1-12)
out=${OUTPUT_ROOT:-"$PWD/runs"}/"$mode-$release"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Run already active in $out" >&2; exit 1; }
exec > >(tee -a "$out/run.log") 2>&1
base=${PYTHON:-python3}
"$base" -B "$here/dgx_preflight.py" --data "$data"
# Preserve the system CUDA-enabled ARM64 PyTorch in each package environment.
prepare() {
  local directory=$1
  shift
  if [[ ! -f "$directory/ready" ]]; then
    "$base" -m venv --system-site-packages "$directory"
    "$directory/bin/python" -m pip install --no-compile "$@"
    touch "$directory/ready"
  fi
}
envs="$PWD/.dgx-env-$release"
if [[ -z ${PYTHON_TRACK1:-} ]]; then
  prepare "$envs/track1" trl==0.23.1 transformers==4.56.2 accelerate==1.10.1 peft==0.17.1 datasets==4.1.1 sentencepiece scikit-learn pandas pyarrow lxml
fi
if [[ -z ${PYTHON_TRACK2:-} ]]; then
  prepare "$envs/track2" 'git+https://github.com/huggingface/transformers.git@58ce8a787d82f3713681921ccd7af29cf2c1d038' accelerate peft lxml tiktoken scikit-learn pandas pyarrow
fi
p1=${PYTHON_TRACK1:-"$envs/track1/bin/python"}
p2=${PYTHON_TRACK2:-"$envs/track2/bin/python"}
train=03_training_colab
global=04_qwen4_global_and_mech_interp
"$p1" -B "$train/generate_authentic_llm_drafts.py" --dgx-spark --input-dir "$data" --output-dir "$out/drafts" "${draft_flags[@]}"
training=(--dgx-spark --input-dir "$data" --draft-dir "$out/drafts" --output-dir "$out/training" "${train_flags[@]}")
"$p1" -B "$train/train_sft_and_grpo.py" --stage sft "${training[@]}"
for arm in arm1 arm2 arm3; do
  "$p1" -B "$train/train_sft_and_grpo.py" --stage grpo --arm "$arm" "${training[@]}"
  "$p1" -B "$train/evaluate_unseen_journals.py" --adapter "$out/training/$arm" --input-dir "$data" --output "$out/unseen_$arm.jsonl" "${blind_flags[@]}"
  "$p1" -B sciedit_env/heldout_eval.py "$out/unseen_$arm.jsonl" "$out/unseen_${arm}_scores.jsonl"
done
"$p1" -B "$here/external_goldmine_eval.py" --export-prompts "$out/external_prompts.jsonl" "${ext_flags[@]}"
"$p1" -B "$here/hybrid_cusum_eval.py" --export-prompts "$out/hybrid_prompts.jsonl" --data "$data" "${hybrid_flags[@]}"
for group in external hybrid; do
  edits=()
  for arm in arm1 arm2 arm3; do
    file="$out/${group}_$arm.jsonl"
    "$p1" -B "$train/evaluate_unseen_journals.py" --prompts "$out/${group}_prompts.jsonl" --adapter "$out/training/$arm" --output "$file"
    edits+=(--edits "$file")
  done
  "$p2" -B "$here/dgx_results.py" --prompts "$out/${group}_prompts.jsonl" --output "$out/${group}_qwen4.jsonl"
  edits+=(--edits "$out/${group}_qwen4.jsonl")
  if [[ $group == external ]]; then
    "$p1" -B "$here/external_goldmine_eval.py" "${ext_flags[@]}" "${edits[@]}" --output "$out/external_scores.jsonl"
  else
    "$p1" -B "$here/hybrid_cusum_eval.py" --data "$data" "${hybrid_flags[@]}" "${edits[@]}" --output "$out/hybrid_scores.jsonl"
  fi
done
for scope in global isolated_paragraph; do
  "$p2" -B "$global/global_fullpaper_eval.py" --data "$data" --output "$out/track2" --backend native_bf16 --mode "$scope" --limit "$papers" --originals "$out/track2/originals" --fetch-originals
done
"$p2" -B "$global/mech_interp_3layer_probing.py" --data "$data" --output "$out/track2" --backend native_bf16 --family both --training "$out/training" --papers "$probes"
"$p1" -B "$here/dgx_results.py" --output "$out" --mode "$mode"
