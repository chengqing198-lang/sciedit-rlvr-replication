"""Small deterministic text decoders for CPU instrumentation and cache-free generation tests."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import re
import zlib
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from mech_interp_3layer_probing import (ALPHAS, ActivationSteeringController, discover_hybrid_components,
                                       grouped_ridge, js_divergence, observe)

GOLD = "Sediment traps retain mineral grains. Clay grains accumulate below the inlet. The sediment traps retain clay."
HOLLOW = "Sediment traps retain mineral grains. Clay grains accumulate below the inlet. Overall, these pivotal findings offer insights."


class MockTokenizer:
    bos_token_id = 1

    def apply_chat_template(self, messages, **kwargs):
        return "<bos> " + messages[0]["content"]

    def __call__(self, text, **kwargs):
        words = list(re.finditer(r"<bos>|\w+|[^\w\s]", text))
        fixed = {"<bos>": 1, "overall": 2, "pivotal": 3, ".": 4, "sediment": 5, "clay": 5,
                 "grains": 5, "traps": 5, "polish": 6, "buzzwords": 7, "concrete": 8}
        ids = [fixed.get(m[0].lower(), 9 + zlib.crc32(m[0].lower().encode()) % 23) for m in words]
        if kwargs.get("return_tensors") == "pt":
            class Batch(dict):
                def to(self, device):
                    return {k: v.to(device) for k, v in self.items()}
            return Batch(input_ids=torch.tensor([ids]))
        return dict(input_ids=ids, offset_mapping=[m.span() for m in words])

    def decode(self, ids, **kwargs):
        return " ".join(("sediment", "clay", "accumulates", "near", "the", "inlet")[int(i) % 6] for i in ids) + "."


class MockRouter(nn.Linear):
    top_k = 2

    def forward(self, h):
        logits = super().forward(h)
        values, ix = logits.softmax(-1).topk(self.top_k)
        return logits, values, ix


class MockMLP(nn.Module):
    def __init__(self, hybrid):
        super().__init__()
        self.act_fn = nn.SiLU()
        if hybrid:
            self.gate = MockRouter(8, 4, bias=False)
        else:
            self.gate_proj = nn.Linear(8, 8, bias=False)

    def forward(self, h):
        if hasattr(self, "gate"):
            logits, _, _ = self.gate(h)
            return torch.cat((logits, logits), -1)
        return self.act_fn(self.gate_proj(h))


class MockDelta(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj_a = nn.Linear(8, 2, bias=False)
        self.in_proj_a.weight.data.zero_()
        self.in_proj_a.weight.data[:, 4] = 2.
        self.A_log = nn.Parameter(torch.zeros(2))
        self.dt_bias = nn.Parameter(torch.zeros(2))

    def forward(self, h):
        return self.in_proj_a(h).sigmoid().mean(-1, keepdim=True) * h


def select_compression_indices(scores, *args, **kwargs):
    return scores.topk(min(4, scores.size(-1))).indices


class MockIndexer(nn.Module):
    def forward(self, h):
        return select_compression_indices(h @ h[:, ::4].transpose(1, 2))


class MockAttention(nn.Module):
    def __init__(self, hybrid):
        super().__init__()
        if hybrid:
            self.indexer = MockIndexer()

    def forward(self, h):
        if hasattr(self, "indexer"):
            self.indexer(h)
        generic = h[..., 2].clamp_min(0).cummax(1).values
        key = h[..., 5].unsqueeze(1)
        sink = h[..., 2].unsqueeze(1)
        scores = (1 - generic[..., None]) * key * 4 + generic[..., None] * sink * 5
        future = torch.ones_like(scores, dtype=torch.bool).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(-1)
        return weights @ h, weights.unsqueeze(1)


class MockBlock(nn.Module):
    def __init__(self, i, hybrid, shift):
        super().__init__()
        if hybrid and i % 4 != 3:
            self.linear_attn = MockDelta()
        else:
            self.self_attn = MockAttention(hybrid)
        if i == 1 and hybrid:
            self.ple = nn.Module()
            self.ple.ple_embedding = nn.Embedding(32, 8)
        self.mlp = MockMLP(hybrid)
        self.shift = shift

    def forward(self, h, ids):
        if hasattr(self, "ple"):
            h = h + .02 * self.ple.ple_embedding(ids)
        a = self.linear_attn(h) if hasattr(self, "linear_attn") else self.self_attn(h)[0]
        return h + .01 * a + self.shift * self.mlp(h)


class Qwen7BMock(nn.Module):
    def __init__(self, arm="Base", hybrid=False):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(81)
            self.embed_tokens = nn.Embedding(32, 8)
            self.embed_tokens.weight.data.mul_(.04)
            self.embed_tokens.weight.data[1:7] = torch.eye(8)[1:7]
            self.layers = nn.ModuleList(MockBlock(i, hybrid, {"Base": .01, "Arm1": .12, "Arm3": .045}[arm])
                                        for i in range(40 if hybrid else 6))
            self.head = nn.Linear(8, 32, bias=False)
        self.config = SimpleNamespace(num_experts_per_tok=2)
        self.eval()

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, **unused):
        h = self.embed_tokens(input_ids)
        # Prompt effects propagate causally into the shared paragraph.
        h = h + .1 * h.cumsum(1) / torch.arange(1, h.size(1) + 1, device=h.device)[None, :, None]
        for layer in self.layers:
            h = layer(h, input_ids)
        return SimpleNamespace(logits=self.head(h))

    def generate(self, input_ids, max_new_tokens=1, **kwargs):
        for _ in range(min(6, max_new_tokens)):
            token = self(input_ids).logits[:, -1].argmax(-1, keepdim=True)
            input_ids = torch.cat((input_ids, token), dim=1)
        return input_ids


class Qwen4HybridMock(Qwen7BMock):
    def __init__(self):
        super().__init__(hybrid=True)


def structured_probe_fixture():
    rng = np.random.default_rng(8)
    x, y, groups = [], [], []
    mixing = rng.normal(size=(3, 8))
    for paper in range(12):
        for _ in range(8):
            lengths = rng.integers(6, 40, size=7)
            density = (lengths[-1] - lengths.mean()) / max(1., lengths.std())
            iqr = np.subtract(*np.percentile(lengths, [75, 25]))
            alternation = np.mean(abs(np.diff(lengths)) / (lengths[1:] + lengths[:-1]))
            target = np.array([density, iqr / 10, alternation])
            x.append(target @ mixing + rng.normal(0, .001, size=8))
            y.append([density, iqr, alternation])
            groups.append(paper)
    return grouped_ridge(x, y, groups, penalty=.01)


@torch.inference_mode()
def dry_run():
    from probe_experiment import representation_drift
    torch.set_num_threads(1)
    start = perf_counter()
    model, tok = Qwen4HybridMock(), MockTokenizer()
    c = discover_hybrid_components(model)
    a = observe(model, tok, GOLD)
    b = observe(model, tok, HOLLOW)
    prompts = {k: observe(model, tok, GOLD, k) for k in ("lexical_ban", "structural")}
    js = {k: js_divergence(a.l1[0]["mean_probabilities"], val.l1[0]["mean_probabilities"])
          for k, val in prompts.items()}
    assert a.l3[3]["entity_lookback_ratio"] > b.l3[3]["entity_lookback_ratio"]
    controller = ActivationSteeringController(a.pooled[27][-1:], b.pooled[27][-1:])
    ids = torch.tensor([b.layout["ids"]])
    logits = []
    for alpha in ALPHAS:
        with controller.apply(c.layers[27], alpha):
            logits.append(model(ids).logits[0, -1].tolist())
            model.generate(ids)
    assert controller.calls == 2 * len(ALPHAS) and not np.allclose(logits[0], logits[-1])
    cv = structured_probe_fixture()
    assert min(cv["r2"]) > .7
    arms = {k: observe(Qwen7BMock(k), tok, GOLD) for k in ("Base", "Arm1", "Arm3")}
    drift = {k: representation_drift(arms["Base"].pooled, row.pooled) for k, row in arms.items()}
    assert len(c.delta) == 30 and list(c.attention) == list(range(3, 40, 4))
    return dict(fixture="synthetic CPU decoder", hybrid_layers=len(c.layers), ple_layers=list(c.ple),
                qsa_layers=list(c.attention), router_prompt_js=js, ridge=cv, dense_drift=drift,
                steering_calls=controller.calls, elapsed_seconds=perf_counter() - start)

