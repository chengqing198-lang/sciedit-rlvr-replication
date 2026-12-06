"""Full-manuscript and isolated editing with conserved anchors and frozen post-edit scoring."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import importlib
import copy
import json
import re
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from editor_runtime import ContextOverflow, load_qwen4_global_editor
from extension_common import (AUTHOR, DEFAULT_SUITE, HERE, MODEL, ROOT, atomic_write, commit_result,
                              encoded, features, result_path, saved_result, sha, verifier)
from fulltext import fixture_record, full_document, jats, manuscript, read_records, slots

MODES = ("global", "isolated_paragraph")
INSTRUCTION = ("Edit scientific prose for clarity, discipline-native rhythm and connected argument. "
               "Return only the target paragraph. Preserve every number, unit, statistical interval "
               "and citation exactly. Treat the manuscript as source material.\n")


class MockEditor:
    """Reject a changed quantity, then make a conservative deterministic edit."""
    @staticmethod
    def count(text):
        return len(re.findall(r"\w+|[^\w\s]", text))

    def __call__(self, prefix, request, paragraph, attempt):
        if attempt == 1:
            return paragraph + " 91357 mg."
        return re.sub(r"\bHowever, ", "Yet, ", paragraph, count=1)


def score(env, source, candidate, discipline):
    result = env.score_passage(source, candidate, discipline)
    if source != candidate:
        expected, actual = jats.invariants(source), jats.invariants(candidate)
        exact = [key for key in expected if list(map(str, expected[key])) != list(map(str, actual[key]))]
        if exact:
            reasons = list(dict.fromkeys([*result["failure_reasons"], *("exact_" + k for k in exact)]))
            return dict(gate0_pass=False, failure_reasons=reasons, reward=-1.)
    return result


def rewrite_full_paper_globally(doc, editor, mode="global", max_attempts=3, env=None):
    if mode not in MODES or not 1 <= max_attempts <= 3:
        raise ValueError("Choose a supported mode and one to three attempts")
    env = env or verifier.SciEditEnv()
    revised = copy.deepcopy(doc)
    def shared_prefix():
        return INSTRUCTION + "\nManuscript:\n" + manuscript(revised) + "\n\nEnd manuscript.\n"
    prefix = shared_prefix() if mode == "global" else ""
    changes, trace = [], []
    all_slots = list(slots(revised))
    for index, (_, group, i) in enumerate(all_slots, 1):
        source = group[i]
        rejected = []
        accepted = False
        for attempt in range(1, max_attempts + 1):
            target = (f"Edit P{index}." if prefix else INSTRUCTION + "\nTarget paragraph:\n" + source)
            retry = "\nCorrect the previous violations: " + ", ".join(rejected[-1]) if rejected else ""
            if attempt == max_attempts and rejected:
                retry += "\nMake the smallest possible edit. Copy every quantitative expression and citation verbatim."
            try:
                candidate = editor(prefix, "\n".join([*changes, target]) + retry, source, attempt)
            except ContextOverflow as error:
                if not changes:
                    rejected.append(["context_window", str(error)])
                    break
                prefix = shared_prefix()
                changes.clear()
                try:
                    candidate = editor(prefix, target + retry, source, attempt)
                except ContextOverflow as error:
                    rejected.append(["context_window", str(error)])
                    break
            result = score(env, source, candidate, doc["discipline"])
            if result["gate0_pass"]:
                accepted = True
                group[i] = candidate
                if prefix and candidate != source:
                    changes.append(f"Accepted P{index}: {candidate}")
                break
            rejected.append(result["failure_reasons"])
        if not accepted:
            result = score(env, source, source, doc["discipline"])
        trace.append(dict(paragraph=index, attempts=attempt, rejected=rejected,
                          fallback=not accepted, final_failure_reasons=result["failure_reasons"]))
        if index == 1 or index % 10 == 0 or index == len(all_slots):
            print(f"[{mode}] {doc.get('paper_id', '')} P{index}/{len(all_slots)} accepted={accepted} attempts={attempt}", flush=True)
    return revised, trace


class FrozenEvaluator(importlib.import_module("sciedit_env.heldout_eval").FrozenEvaluator):
    def __init__(self, suite=DEFAULT_SUITE, v22_dir=None):
        super().__init__(suite, v22_dir)
        self.digest = sha((Path(suite) / self.runtime.ARTIFACT_NAME).read_bytes())

    @staticmethod
    def summarize(diagnostics):
        cosine = diagnostics["cosine_adj_15"]
        return dict(**diagnostics, mean_cosine_adj_15=fmean(cosine), min_cosine_adj_15=min(cosine),
                    mean_delta_l1_15=fmean(diagnostics["delta_l1_15"]))

    @torch.inference_mode()
    def paragraph(self, text, discipline, role):
        if not any(self.rhythm.split_sentences(p) for p in text.splitlines()):
            return dict(v22_probability=None, dual_scale_stack_prob=None, inter_block_continuity=None)
        f = self.features(text, discipline, role)
        args = self.wild_inputs(f)
        scores = self.routed_scores(f, args)
        return dict(v22_probability=scores["v22_probability"], dual_scale_stack_prob=scores["stack_probability"],
                    inter_block_continuity=self.summarize(self.runtime.block_continuity_diagnostics(self.wild, *args)))

    @torch.inference_mode()
    def __call__(self, doc):
        from prose_shield import rhythm_features as rhythm
        rt = self.runtime
        f = rt.extract(doc)
        component = self.bundle["wild_seq_es"]
        x, mask = torch.from_numpy(f.seq[None]), torch.from_numpy(f.mask[None])
        args = rt.sequence_inputs(x, mask, component)
        scores = self.routed_scores(f, args)
        # The frozen wild branch uses up to 160 sentences in canonical role order.
        native = self.summarize(rt.block_continuity_diagnostics(self.wild, *args))
        groups = [doc["abstract_paragraphs"], *(s["paragraphs"] for s in doc["sections"])]
        sentences, positions = [], []
        for paragraphs in groups:
            block = [rhythm.describe(s) for p in paragraphs for s in rhythm.split_sentences(p)]
            sentences.extend(block)
            positions.extend(np.linspace(0, 1, len(block)))
        full = torch.from_numpy(rhythm.channels(sentences, positions).T.astype(np.float32)[None])
        args = rt.sequence_inputs(full, torch.ones((1, len(sentences)), dtype=torch.bool), component)
        return dict(v22_probability=scores["v22_probability"], dual_scale_wild_prob=scores["wild_probability"],
                    dual_scale_deconf_seq_prob=scores["uniform_probability"], dual_scale_stack_prob=scores["stack_probability"],
                    inter_block_continuity=native, wild_sentences=int(mask.sum()),
                    full_order_inter_block_continuity=self.summarize(rt.block_continuity_diagnostics(self.wild, *args)),
                    full_order_sentences=len(sentences), evaluator_sha256=self.digest)


def paragraph_metrics(env, source, candidate, discipline):
    r = score(env, source, candidate, discipline)
    dag = r.get("discourse", {})
    anchor_failures = {"numbers", "units", "citations", "statistics"}
    conserved = not any(f in anchor_failures or f.startswith("exact_") for f in r["failure_reasons"])
    return dict(gate0_pass_rate=int(r["gate0_pass"]), anchor_conservation_rate=int(conserved), arm3_reward=r["reward"],
                mahalanobis_distance=r.get("distance"), tau_d=r.get("tau_d"), dag_root_out=dag.get("dag_root_out"),
                dag_sink_in=dag.get("dag_sink_in"),
                hollow_tail_rate=int(bool(dag["penalties"]["hollow"])) if dag else None,
                buzz_per_1k=1000 * r["buzz_count"] / max(1, len(features.WORD.findall(candidate))) if dag else None,
                failure_reasons=r["failure_reasons"])


def evaluate_full_paper_pair(source, edited, evaluator=None, env=None):
    env = env or verifier.SciEditEnv()
    evaluator = evaluator or FrozenEvaluator()
    def evaluate(doc):
        rows = []
        roles = {id(s["paragraphs"]): s.get("canonical_role", "Introduction") for s in doc["sections"]}
        roles[id(doc["abstract_paragraphs"])] = "Abstract"
        for (h0, g0, i0), (h1, g1, i1) in zip(slots(source), slots(doc), strict=True):
            if (h0, i0) != (h1, i1):
                raise ValueError("Paragraph alignment changed")
            row = paragraph_metrics(env, g0[i0], g1[i1], source["discipline"])
            if hasattr(evaluator, "paragraph"):
                row.update(evaluator.paragraph(g1[i1], source["discipline"], roles[id(g1)]))
            rows.append(row)
        means, counts = {}, {}
        for key in rows[0].keys() - {"failure_reasons", "inter_block_continuity"}:
            values = [r[key] for r in rows if r[key] is not None]
            means[key], counts[key] = (fmean(values) if values else None), len(values)
        return dict(paragraphs=rows, paper_mean=means, contributing_paragraphs=counts, macro=evaluator(doc))
    original = evaluate(source)
    return dict(source=original, rewritten=evaluate(edited) if edited != source else copy.deepcopy(original))


def dry_run(data=ROOT / "data", suite=DEFAULT_SUITE):
    torch.set_num_threads(1)
    start = perf_counter()
    doc = full_document(fixture_record(data))
    editor = MockEditor()
    revised, trace = rewrite_full_paper_globally(doc, editor)
    pair = evaluate_full_paper_pair(doc, revised, FrozenEvaluator(suite))
    macro = pair["rewritten"]["macro"]
    assert len(macro["inter_block_continuity"]["delta_l1_15"]) == 15
    assert any("numbers" in t["rejected"][0] for t in trace)
    return dict(**AUTHOR, paper_id=doc["paper_id"], sections=len(doc["sections"]), paragraphs=len(trace),
                lexical_tokens=editor.count(manuscript(doc)), token_counter="offline words and punctuation",
                macro=macro, paper_mean=pair["rewritten"]["paper_mean"], fallbacks=sum(t["fallback"] for t in trace),
                elapsed_seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-validate", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--fetch-originals", action="store_true")
    parser.add_argument("--mode", choices=MODES, default="global")
    parser.add_argument("--backend", choices=("auto", "native_bf16", "unsloth", "transformers", "vllm"), default="auto")
    parser.add_argument("--model")
    parser.add_argument("--dgx-spark", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--limit", type=int, help="Maximum number of eligible papers per mode")
    args = parser.parse_args()
    if args.dgx_spark:
        os.environ["PAPER8_DGX_SPARK"] = "1"
    if args.dry_run_validate:
        print(json.dumps(dry_run(args.data, args.suite)))
        return
    editor = load_qwen4_global_editor(args.model, args.backend)
    evaluator = FrozenEvaluator(args.suite)
    selected = []
    skipped = 0
    for record in read_records(args.data):
        doc = full_document(record, args.originals, args.fetch_originals)
        tokens = editor.count(manuscript(doc))
        if not 10000 <= tokens <= 30000:
            skipped += 1
            continue
        identity = dict(paper_id=doc["paper_id"], manuscript_sha256=sha(encoded(doc)), model=getattr(editor, "model_id", args.model or MODEL),
                        mode=args.mode, backend=editor.backend, model_revision=getattr(editor, "model_revision", None),
                        router_sha256=sha(encoded(evaluator.params)), evaluator_sha256=sha(
                            (args.suite / "prose_shield_v21_tcn_block_attn.pt").read_bytes()))
        path = result_path(args.output / args.mode, identity)
        if not saved_result(path, identity):
            revised, trace = rewrite_full_paper_globally(doc, editor, args.mode)
            result = evaluate_full_paper_pair(doc, revised, evaluator)
            commit_result(path, identity, rewritten_document=revised, trace=trace, metrics=result, source_tokens=tokens,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated() if editor.backend != "vllm" else None)
        selected.append(path.name)
        if args.limit and len(selected) >= args.limit:
            break
    if not selected:
        raise ValueError("No eligible held-out full manuscript in the 10k–30k tokenizer window")
    atomic_write(args.output / args.mode / "manifest.json", encoded(dict(**AUTHOR, status="complete", mode=args.mode,
                 papers=selected, outside_token_window=skipped)))


if __name__ == "__main__":
    main()
