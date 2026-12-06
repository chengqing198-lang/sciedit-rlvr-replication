"""Forward-only measurements of lexical routing, sentence cadence and terminal entity attention."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import contextlib
import importlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extension_common import DEFAULT_SUITE, HERE, MODEL, ROOT, features

PROMPTS = dict(standard="Polish this scientific paragraph.",
               lexical_ban="Polish this scientific paragraph without buzzwords or stock phrases.",
               structural="Preserve scientific anchors, vary sentence rhythm and connect the ending to concrete entities.")
ALPHAS = (-1., 0., 1., 2.)
GENERIC = re.compile(r"\boverall\b|\btaken together\b|,\s*highlighting\b|\bcollectively\b|\bin summary\b", re.I)


@dataclass
class Components:
    layers: list
    embedding: nn.Module
    ple: dict
    routers: dict
    delta: dict
    attention: dict
    indexers: dict
    dense_gates: dict


def discover_hybrid_components(model):
    candidates = [(n, m) for n, m in model.named_modules() if n.split(".")[-1] == "layers"
                  and isinstance(m, nn.ModuleList) and len(m) and hasattr(m[0], "mlp")]
    if len(candidates) != 1:
        raise ValueError(f"Expected one text decoder, found {[n for n, _ in candidates]}")
    layers = list(candidates[0][1])
    c = Components(layers, model.get_input_embeddings(), {}, {}, {}, {}, {}, {})
    for i, block in enumerate(layers):
        for path in ("ple.ple_embedding", "engram", "ple"):
            try:
                module = block.get_submodule(path)
            except AttributeError:
                continue
            c.ple[i] = module
            break
        for name in ("gate", "router"):
            if (router := getattr(block.mlp, name, None)) is not None:
                c.routers[i] = router
                break
        if (linear := getattr(block, "linear_attn", None)) is not None:
            c.delta[i] = linear
        if (attention := getattr(block, "self_attn", None)) is not None:
            c.attention[i] = attention
            if hasattr(attention, "indexer"):
                c.indexers[i] = attention.indexer
        if i not in c.routers and hasattr(block.mlp, "gate_proj"):
            c.dense_gates[i] = block.mlp.gate_proj
    if not c.attention:
        raise ValueError("No observable attention layers")
    return c


def token_layout(tokenizer, text, prompt):
    content = PROMPTS[prompt] + "\n\n" + text
    rendered = tokenizer.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                             add_generation_prompt=False, enable_thinking=False)
    start = rendered.rindex(text)
    tokenized = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offsets = tokenized["offset_mapping"]
    def overlaps(left, right):
        return [i for i, (a, b) in enumerate(offsets) if b > left + start and a < right + start and b > a]
    sentences, sentence_texts, roots, body, generic, buzz, words = [], [], [], [], [], [], []
    cursor = 0
    for sentence in features.sentence_parts(text):
        if not sentence:
            continue
        left = text.index(sentence, cursor)
        cursor = left + len(sentence)
        sentences.append(overlaps(left, cursor))
        sentence_texts.append(sentence)
    if len(sentences) < 2 or any(not s for s in sentences):
        raise ValueError("Two token-aligned sentences are required")
    for m in GENERIC.finditer(text):
        generic.extend(overlaps(*m.span()))
    bos = getattr(tokenizer, "bos_token_id", None)
    generic.extend(i for i, token in enumerate(tokenized["input_ids"]) if token == bos)
    root_set, terminal_start = set(sentences[0]), sentences[-1][0]
    for word in features.WORD.finditer(text):
        lower = word[0].lower()
        ids = overlaps(*word.span())
        words.extend(ids)
        if lower in features.BUZZ_SET:
            buzz.extend(ids)
        if features.token_traits(lower)[2]:
            for i in ids:
                if i < terminal_start and i not in generic:
                    (roots if i in root_set else body).append(i)
    target = sorted({i for sent in sentences for i in sent})
    return dict(ids=tokenized["input_ids"], sentences=sentences, sentence_texts=sentence_texts, target=target,
                boundary=[s[-1] for s in sentences], roots=sorted(set(roots)), body=sorted(set(body)),
                generic=sorted(set(generic)), buzz=sorted(set(buzz)), words=sorted(set(words)))


def _entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


def probe_l1_ple_moe_routing(logits, top_k):
    p = logits.float().softmax(-1)
    probs, indices = p.topk(top_k, -1)
    counts = torch.bincount(indices.flatten(), minlength=p.size(-1)).float()
    ranks = torch.arange(1, len(counts) + 1, device=p.device, dtype=counts.dtype)
    gini = (2 * ranks - len(counts) - 1) @ counts.sort().values / (len(counts) * counts.sum())
    return dict(token_entropy=_entropy(p).tolist(), mean_entropy=float(_entropy(p).mean()),
                mean_probabilities=p.mean(0).tolist(), topk_indices=indices.tolist(),
                topk_probabilities=probs.tolist(), utilization_gini=float(gini))


def js_divergence(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    mid = (p + q) / 2
    def kl(a):
        valid = a > 0
        return np.sum(a[valid] * np.log(a[valid] / mid[valid]))
    return float((kl(p) + kl(q)) / 2)


def probe_l2_deltanet_cadence(gamma, boundary, target):
    gamma = gamma.float()
    if gamma.ndim != 2 or not torch.isfinite(gamma).all() or gamma.min() < 0 or gamma.max() > 1:
        raise ValueError("Expected token-by-head retention probabilities")
    valid = [i for i in boundary if i > 0]
    reset = gamma[[i - 1 for i in valid]] - gamma[valid] if valid else gamma[:0]
    return dict(gamma=gamma[target].tolist(), boundary_reset=reset.mean(-1).tolist(),
                temporal_variance=float(gamma[target].var(0, unbiased=False).mean()))


def grouped_ridge(x, y, groups, folds=5, penalty=1.):
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    unique = np.unique(groups)
    if not (len(x) == len(y) == len(groups)) or min(len(unique), folds) < 2 or penalty <= 0:
        raise ValueError("Ridge needs aligned samples, a positive penalty and two distinct paper groups")
    predictions = np.empty_like(y)
    splits = []
    for held in np.array_split(unique, min(folds, len(unique))):
        test = np.isin(groups, held)
        train = ~test
        mx, my = x[train].mean(0), y[train].mean(0)
        scale = x[train].std(0)
        scale[scale < 1e-8] = 1
        a, b = (x[train] - mx) / scale, y[train] - my
        if a.shape[1] > a.shape[0]:
            w = a.T @ np.linalg.solve(a @ a.T + penalty * np.eye(len(a)), b)
        else:
            w = np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ b)
        predictions[test] = ((x[test] - mx) / scale) @ w + my
        splits.append(held.tolist())
    ss = np.atleast_1d(((y - y.mean(0)) ** 2).sum(0))
    error = np.atleast_1d(((y - predictions) ** 2).sum(0))
    return dict(r2=[float(1 - e / s) if s > 1e-12 else None for e, s in zip(error, ss)],
                held_out_groups=splits, samples=len(x))


def probe_l3_qsa_entity_lookback_and_steering(weights, layout):
    if not torch.is_tensor(weights) or weights.ndim != 4 or weights.shape[-1] != len(layout["ids"]):
        raise ValueError("Dense token-addressed attention weights are required; select eager attention")
    a = weights[0, :, layout["sentences"][-1], :].float()
    result = {}
    for key in ("roots", "body", "generic"):
        per_query = a[..., layout[key]].sum(-1)
        result[key + "_terminal_by_head"] = per_query.tolist()
        mass = per_query.mean(-1)
        result[key + "_by_head"] = mass.tolist()
        result[key + "_mass"] = float(mass.mean())
    entity = result["roots_mass"] + result["body_mass"]
    total = entity + result["generic_mass"]
    result["entity_lookback_ratio"] = entity / total if total > 0 else None
    return result


class ActivationSteeringController:
    def __init__(self, human, hollow):
        human, hollow = torch.as_tensor(human).float(), torch.as_tensor(hollow).float()
        direction = human.mean(0) - hollow.mean(0)
        if direction.ndim != 1 or direction.norm() < 1e-8:
            raise ValueError("Contrast needs distinct populations of residual vectors")
        self.direction = direction / direction.norm()
        self.sigma = torch.cat((human, hollow)).std(0, unbiased=False).square().mean().sqrt()
        self.calls = 0

    @contextlib.contextmanager
    def apply(self, layer, alpha):
        def steer(module, args, output):
            assert not torch.is_grad_enabled()
            self.calls += 1
            h = output[0] if isinstance(output, tuple) else output
            edited = h.clone()
            edited[:, -1] += (alpha * self.sigma * self.direction).to(h)
            return (edited, *output[1:]) if isinstance(output, tuple) else edited
        handle = layer.register_forward_hook(steer)
        try:
            yield
        finally:
            handle.remove()


@dataclass
class Observation:
    l1: dict
    l2: dict
    l3: dict
    pooled: dict
    layout: dict


@torch.inference_mode()
def observe(model, tokenizer, text, prompt="standard"):
    c = discover_hybrid_components(model)
    layout = token_layout(tokenizer, text, prompt)
    target = layout["target"]
    tokens = torch.tensor([layout["ids"]], device=c.embedding.weight.device)
    l1, l2, l3, pooled = {}, {}, {}, {}
    initial = {}
    def watch(stack, module, fn):
        def hook(mod, args, output):
            assert not torch.is_grad_enabled()
            fn(output)
        stack.callback(module.register_forward_hook(hook).remove)
    def capture_state(i, out):
        h = out[0] if isinstance(out, tuple) else out
        pooled[i] = torch.stack([h[0, s].float().mean(0) for s in layout["sentences"]]).cpu().numpy()
        if i in c.dense_gates and i < max(1, len(c.layers) // 3):
            projection = model.get_output_embeddings()
            for name, indices in classes.items():
                entropies = []
                for batch in range(0, len(indices), 16):
                    logits = projection(h[0, indices[batch:batch + 16]])
                    entropies.extend(_entropy(logits.float().softmax(-1)).tolist())
                l1[i][name + "_projection_entropy"] = float(np.mean(entropies)) if entropies else None
    classes = {"cliche": layout["buzz"], "plain": sorted(set(layout["words"]) - set(layout["buzz"]))}
    def dense_gate(i, out):
        act = c.layers[i].mlp.act_fn(out)
        for name, ix in classes.items():
            l1[i][name + "_gate_sparsity"] = float((act[0, ix].abs() < .01).float().mean()) if ix else None
    def ple(i, out):
        ratio = out[0, target].float().norm(dim=-1).cpu() / initial["norm"].clamp_min(1e-12)
        l1[i]["ple_norm_ratio"] = ratio.tolist()
    def route(i, module, out):
        logits = out[0] if isinstance(out, tuple) else out
        top = getattr(module, "top_k", getattr(model.config, "num_experts_per_tok", 1))
        l1[i].update(probe_l1_ple_moe_routing(logits.reshape(-1, logits.shape[-1])[target], top))
    def decay(i, module, out):
        gamma = (-module.A_log.float().exp() * F.softplus(out[0].float() + module.dt_bias.float())).exp()
        l2[i] = probe_l2_deltanet_cadence(gamma, layout["boundary"], target)
    with contextlib.ExitStack() as stack:
        watch(stack, c.embedding, lambda out: initial.update(norm=out[0, target].float().norm(dim=-1).cpu()))
        for i, layer in enumerate(c.layers):
            l1[i] = {}
            watch(stack, layer, lambda out, i=i: capture_state(i, out))
        for i, module in c.ple.items():
            watch(stack, module, lambda out, i=i: ple(i, out))
        for i, module in c.routers.items():
            watch(stack, module, lambda out, i=i, m=module: route(i, m, out))
        for i, module in c.dense_gates.items():
            if i < max(1, len(c.layers) // 3):
                watch(stack, module, lambda out, i=i: dense_gate(i, out))
        for i, module in c.delta.items():
            watch(stack, module.in_proj_a, lambda out, i=i, m=module: decay(i, m, out))
        for i, module in c.attention.items():
            l3[i] = {}
            watch(stack, module, lambda out, i=i: l3[i].update(probe_l3_qsa_entity_lookback_and_steering(out[1], layout)))
        # The reference indexer returns selected KV indices. Capture the actual pre-selection
        # scores at its selection function while its forward call is active.
        active = []
        patched = set()
        def enter(i):
            def before(module, args):
                assert not torch.is_grad_enabled()
                active.append(i)
            return before
        for i, indexer in c.indexers.items():
            owner = importlib.import_module(type(indexer).__module__)
            if not hasattr(owner, "select_compression_indices"):
                raise ValueError(f"Indexer score interface unavailable for {type(indexer).__name__}")
            if owner not in patched:
                original = owner.select_compression_indices
                def select(scores, *args, _select=original, **kwargs):
                    assert not torch.is_grad_enabled()
                    if active:
                        n = active[-1]
                        l3[n]["indexer_terminal_block_scores"] = scores[0, layout["sentences"][-1]].float().tolist()
                    return _select(scores, *args, **kwargs)
                stack.enter_context(patch.object(owner, "select_compression_indices", select))
                patched.add(owner)
            stack.callback(indexer.register_forward_pre_hook(enter(i)).remove)
            def indices(out, i=i):
                l3[i]["terminal_selected_indices"] = [row[row >= 0].tolist() for row in out[0, layout["sentences"][-1]]]
                active.pop()
            watch(stack, indexer, indices)
        model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False,
              output_attentions=True, logits_to_keep=1)
    if set(l2) != set(c.delta) or any("indexer_terminal_block_scores" not in l3[i] for i in c.indexers):
        raise RuntimeError("Instrumentation did not observe all requested components")
    return Observation(l1, l2, l3, pooled, layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-validate", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--family", choices=("hybrid", "dense", "both"), default="both")
    parser.add_argument("--model")
    parser.add_argument("--dgx-spark", action="store_true")
    parser.add_argument("--backend", choices=("auto", "native_bf16", "unsloth", "transformers"), default="auto")
    parser.add_argument("--papers", type=int, default=8)
    args = parser.parse_args()
    if args.dgx_spark:
        os.environ["PAPER8_DGX_SPARK"] = "1"
    if args.dry_run_validate:
        from probe_fixtures import dry_run
        print(json.dumps(dry_run()))
    else:
        from probe_experiment import run
        run(args)


if __name__ == "__main__":
    main()
