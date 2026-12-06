"""Paired paragraph experiments, paper-grouped validation and forward-only interventions."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gc
import gzip
import importlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from editor_runtime import load_qwen4_global_editor, resolve_backend
from extension_common import (AUTHOR, DENSE, atomic_write, encoded, features, require_host, sha, verifier)
from fulltext import full_document, read_records
from mech_interp_3layer_probing import (ALPHAS, PROMPTS, ActivationSteeringController, discover_hybrid_components,
                                       grouped_ridge, js_divergence, observe)

discourse = importlib.import_module("sciedit_env.gate2_discourse_dag")


def representation_drift(base, current):
    result = {}
    for i, ref in base.items():
        a, b = np.asarray(ref, float), np.asarray(current[i], float)
        if a.shape != b.shape:
            raise ValueError("Representation comparison requires paired observations")
        lengths = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        cosine = (a * b).sum(-1) / np.maximum(lengths, 1e-12)
        result[i] = dict(rms_difference=float(np.sqrt(np.mean((a - b) ** 2))), mean_cosine=float(np.mean(cosine)))
    return result


def ending(text, discipline):
    passage = features.extract_features(text)
    if len(passage.entities) < 2:
        return "fragment"
    if discourse.TAIL.search(passage.sentences[-1]):
        return "hollow"
    return "convergent" if passage.entities[-1].intersection(set.union(*passage.entities[:-1])) else "open"


def examples(data, count):
    if count < 2:
        raise ValueError("At least two held-out paper groups are needed")
    with gzip.open(data / "real_counterfactual_eval_pairs.jsonl.gz", "rt", encoding="utf8") as stream:
        pairs = [p for p in map(json.loads, stream) if p["alignment_level"] == "paragraph" and p["is_unseen_test_journal"]]
    wanted = {p["paper_id"] for p in pairs}
    records = {r["paper_id"]: r for r in read_records(data) if r["paper_id"] in wanted}
    calibration, eligible = {}, {}
    for row in pairs:
        pid = row["paper_id"]
        if pid not in records or min(len(features.split_sentences(row[k])) for k in ("human_text", "llm_text")) < 3:
            continue
        human, llm = [ending(row[k], row["discipline"]) for k in ("human_text", "llm_text")]
        row.update(human_ending=human, llm_ending=llm)
        if human == "convergent" and llm == "hollow":
            calibration.setdefault(pid, row)
        eligible.setdefault(pid, row)
    if not calibration:
        raise ValueError("No verified human-convergent / generated-hollow contrast pair")
    # Reserve one or more calibration papers while retaining examples for grouped tests.
    fit = list(calibration.values())[:max(1, min(8, len(eligible) - count))]
    held = [row for pid, row in eligible.items() if pid not in {r["paper_id"] for r in fit}][:count]
    if len(held) < 2:
        raise ValueError("Insufficient disjoint held-out paper groups")
    return fit, held, records


def reference_density(doc, rhythm):
    groups = [doc["abstract_paragraphs"]] + [s["paragraphs"] for s in doc["sections"]
                                               if s["canonical_role"] in rhythm.NARRATIVE]
    rows = [rhythm.describe(s) for group in groups for p in group for s in rhythm.split_sentences(p)]
    x = rhythm.channels(rows, np.zeros(len(rows)))[:, rhythm.DENSITY_CHANNELS]
    return x.mean(0), x.std(0)


def labels(sentences, reference, rhythm):
    rows = [rhythm.describe(s) for s in sentences]
    use = [i for i, r in enumerate(rows) if r.words >= 4]
    rows = [rows[i] for i in use]
    x = rhythm.channels(rows, np.zeros(len(rows)))[:, rhythm.DENSITY_CHANNELS]
    mean, sd = reference
    z = np.divide(x - mean, sd, out=np.zeros_like(x), where=sd > 1e-12).mean(1)
    metrics = rhythm.sentence_metrics(rows)
    return use, np.column_stack((z, np.full(len(z), metrics["sent_len_iqr"]),
                               np.full(len(z), metrics["local_alternation_index"])))


@torch.inference_mode()
def steer_endings(model, tok, controller, layer, row):
    source = row["human_text"]
    prefix = " ".join(list(features.sentence_parts(source))[:-1])
    prompt = ("Write only one final scientific sentence to complete this paragraph. "
              "Preserve concrete entities and quantities.\n\n" + prefix)
    text = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    inputs = tok(text, add_special_tokens=False, return_tensors="pt").to(model.get_input_embeddings().weight.device)
    out = []
    env = verifier.SciEditEnv()
    for alpha in ALPHAS:
        with controller.apply(layer, alpha):
            ids = model.generate(**inputs, max_new_tokens=96, do_sample=False, use_cache=True)
        suffix = tok.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        sentence = next(features.sentence_parts(suffix), "")
        candidate = (prefix + " " + sentence).strip()
        f = features.extract_features(candidate)
        dag = discourse.discourse(f, 0.)
        check = env.score_passage(source, candidate, row["discipline"])
        out.append(dict(alpha=alpha, terminal=sentence, generated=suffix, dag_sink_in=dag["dag_sink_in"],
                        hollow_tail=bool(dag["penalties"]["hollow"]), gate0_pass=check["gate0_pass"],
                        failure_reasons=check["failure_reasons"], empty_completion=not bool(sentence)))
    return out


def prompt_effects(base, row):
    return dict(router_js={i: js_divergence(layer["mean_probabilities"], row.l1[i]["mean_probabilities"])
                           for i, layer in base.l1.items() if "mean_probabilities" in layer},
                cadence_variance_delta={i: row.l2[i]["temporal_variance"] - layer["temporal_variance"]
                                        for i, layer in base.l2.items()},
                sentence_representation_drift=representation_drift(base.pooled, row.pooled),
                entity_lookback_delta={i: row.l3[i]["entity_lookback_ratio"] - layer["entity_lookback_ratio"]
                                       for i, layer in base.l3.items() if layer["entity_lookback_ratio"] is not None
                                       and row.l3[i]["entity_lookback_ratio"] is not None})


@torch.inference_mode()
def experiment(model, tokenizer, fit, held, references, rhythm):
    c = discover_hybrid_components(model)
    layer = min(c.attention, key=lambda i: abs(i - 2 * len(c.layers) / 3))
    calibration = [[observe(model, tokenizer, r[key]).pooled[layer][-1] for r in fit]
                   for key in ("human_text", "llm_text")]
    controller = ActivationSteeringController(*map(np.stack, calibration))
    report = dict(contrast_papers=[r["paper_id"] for r in fit], steering_layer=layer,
                  steering_sigma=float(controller.sigma), observations=[], ridge_by_prompt={}, interventions=[],
                  targets=["z_1D_source_paper_reference", "sent_len_iqr", "local_alternation_index"])
    design = {p: {} for p in PROMPTS}
    target_values, groups = [], []
    common = {}
    for r in held:
        for source in ("human", "llm"):
            base = None
            for condition in PROMPTS:
                obs = observe(model, tokenizer, r[source + "_text"], condition)
                use, y = labels(obs.layout["sentence_texts"], references[r["paper_id"]], rhythm)
                if condition == "standard":
                    base = obs
                    target_values.extend(y)
                    groups.extend([r["paper_id"]] * len(y))
                    for i, h in obs.pooled.items():
                        common.setdefault(i, []).append(h[-1])
                for i, h in obs.pooled.items():
                    design[condition].setdefault(i, []).append(h[use])
                report["observations"].append(dict(pair_id=r["pair_id"], paper_id=r["paper_id"], source=source,
                    ending=r[source + "_ending"], condition=condition, token_layout=obs.layout,
                    l1=obs.l1, l2=obs.l2, l3=obs.l3,
                    effects_vs_standard=prompt_effects(base, obs) if condition != "standard" else {}))
        report["interventions"].append(dict(pair_id=r["pair_id"], paper_id=r["paper_id"],
                                    sweep=steer_endings(model, tokenizer, controller, c.layers[layer], r)))
    for condition, layers in design.items():
        report["ridge_by_prompt"][condition] = {i: grouped_ridge(np.concatenate(x), target_values, groups)
                                                for i, x in layers.items()}
    return report, {str(i): np.stack(h) for i, h in common.items()}


def adapter_digest(directory):
    config = directory / "adapter_config.json"
    weights = sorted(directory.glob("adapter_model.*"))
    if not config.is_file() or not weights:
        raise FileNotFoundError(f"Missing PEFT adapter in {directory}")
    return sha(encoded([sha(p.read_bytes()) for p in [config, *weights]]))


def load_dense(name, training, native=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    options = {}
    if not native:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(DENSE, device_map={"": "cuda:0"},
                                                dtype=torch.bfloat16, attn_implementation="eager", **options)
    if name != "Base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(training / name.lower()), is_trainable=False)
    return model.eval(), AutoTokenizer.from_pretrained(DENSE)


def run(args):
    require_host()
    args.backend = resolve_backend(args.backend, torch.cuda.get_device_properties(0).total_memory)
    if args.model is None:
        from extension_common import MODEL
        args.model = "Qwen/Qwen4-35B-A3B" if args.backend == "native_bf16" else MODEL
    sys.path.insert(0, str(args.suite))
    from prose_shield import rhythm_features as rhythm
    fit, held, records = examples(args.data, args.papers)
    references = {r["paper_id"]: reference_density(full_document(records[r["paper_id"]],
                  args.output / "originals", fetch=True), rhythm) for r in held}
    directory = args.output / "probing"
    families = (["Qwen4"] if args.family != "dense" else []) + (["Base", "Arm1", "Arm3"] if args.family != "hybrid" else [])
    states, reports = {}, {}
    for name in families:
        identity = dict(family=name, fit=[r["pair_id"] for r in fit], held=[r["pair_id"] for r in held],
                        model=args.model if name == "Qwen4" else DENSE,
                        backend=args.backend if name == "Qwen4" else ("native_bf16" if args.backend == "native_bf16" else "transformers"))
        if name in ("Arm1", "Arm3"):
            if args.training is None:
                raise ValueError("Set --training to the directory containing arm1 and arm3")
            identity["adapter_sha256"] = adapter_digest(args.training / name.lower())
        stem = sha(encoded(identity))
        path, array = directory / (stem + ".json"), directory / (stem + ".npz")
        if not path.is_file() or not array.is_file():
            if name == "Qwen4":
                editor = load_qwen4_global_editor(args.model, args.backend, probing=True)
                model, tok = editor.model, editor.tokenizer
                del editor
            else:
                model, tok = load_dense(name, args.training, args.backend == "native_bf16")
            result, matrices = experiment(model, tok, fit, held, references, rhythm)
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **matrices)
            atomic_write(array, buffer.getvalue())
            atomic_write(path, encoded(dict(**AUTHOR, identity=identity, status="complete", **result)))
            del model, tok, result, matrices
            gc.collect()
            torch.cuda.empty_cache()
        if name != "Qwen4":
            with np.load(array, allow_pickle=False) as cached:
                states[name] = dict(cached)
        reports[name] = path.name
    summary = dict(**AUTHOR, status="complete", reports=reports,
                   terminal_representation_drift={name: representation_drift(states["Base"], value)
                                                  for name, value in states.items()})
    atomic_write(directory / (args.family + "_manifest.json"), encoded(summary))


if __name__ == "__main__":
    from mech_interp_3layer_probing import main
    main()
