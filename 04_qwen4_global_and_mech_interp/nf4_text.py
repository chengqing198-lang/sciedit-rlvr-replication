"""Stream the published text tower, quantizing packed MoE matrices one expert at a time."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import re
from collections import defaultdict

import torch
from torch import nn


class PackedExperts(nn.Module):
    def __init__(self, activation):
        super().__init__()
        self.act = activation
        self.gate_up_proj = nn.ModuleList()
        self.down_proj = nn.ModuleList()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        for expert in top_k_index.unique().tolist():
            token, slot = torch.where(top_k_index == expert)
            gate, up = self.gate_up_proj[expert](hidden_states[token]).chunk(2, dim=-1)
            projected = self.down_proj[expert](self.act(gate) * up)
            result.index_add_(0, token, (projected * top_k_weights[token, slot, None]).to(result.dtype))
        return result


class FP8PackedExperts(nn.Module):
    """Store rank-3 MoE expert banks in FP8 (e4m3fn) with per-row BF16 scales on unified memory."""
    def __init__(self, activation, num_experts):
        super().__init__()
        self.act_fn = activation
        self.num_experts = num_experts
        self.register_buffer("gate_up_proj", None, persistent=False)
        self.register_buffer("gate_up_scale", None, persistent=False)
        self.register_buffer("down_proj", None, persistent=False)
        self.register_buffer("down_scale", None, persistent=False)

    def set_bank(self, field, tensor_cpu):
        experts, out_dim, in_dim = tensor_cpu.shape
        q_out = torch.empty((experts, out_dim, in_dim), dtype=torch.float8_e4m3fn, device="cuda:0")
        s_out = torch.empty((experts, out_dim, 1), dtype=torch.bfloat16, device="cuda:0")
        for start in range(0, experts, 32):
            chunk = tensor_cpu[start:start + 32].to(device="cuda:0", dtype=torch.float32)
            scale = chunk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
            q_out[start:start + 32] = (chunk / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            s_out[start:start + 32] = scale.to(torch.bfloat16)
            del chunk, scale
        setattr(self, field, q_out)
        setattr(self, "gate_up_scale" if field == "gate_up_proj" else "down_scale", s_out)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        dtype = hidden_states.dtype
        n_tok = hidden_states.shape[0]
        if n_tok <= 32:
            k_slots = top_k_index.shape[1]
            flat_idx = top_k_index.reshape(-1)
            x_rep = hidden_states.unsqueeze(1).expand(-1, k_slots, -1).reshape(-1, hidden_states.shape[-1], 1)
            w_gu = self.gate_up_proj[flat_idx].to(dtype) * self.gate_up_scale[flat_idx]
            gate, up = torch.bmm(w_gu, x_rep).squeeze(-1).chunk(2, dim=-1)
            act = (self.act_fn(gate) * up).unsqueeze(-1)
            w_d = self.down_proj[flat_idx].to(dtype) * self.down_scale[flat_idx]
            proj = torch.bmm(w_d, act).squeeze(-1).view(n_tok, k_slots, -1)
            return (proj * top_k_weights.unsqueeze(-1).to(dtype)).sum(dim=1)
        k_slots = top_k_index.shape[1]
        flat_experts = top_k_index.reshape(-1)
        order = torch.argsort(flat_experts)
        counts = torch.bincount(flat_experts[order].clamp(0, self.num_experts), minlength=self.num_experts + 1).tolist()
        token_indices = torch.div(order, k_slots, rounding_mode="floor")
        slot_indices = order % k_slots
        result = torch.zeros_like(hidden_states)
        cursor = 0
        for expert in range(self.num_experts):
            count = counts[expert]
            if count == 0:
                continue
            sel = slice(cursor, cursor + count)
            cursor += count
            token = token_indices[sel]
            slot = slot_indices[sel]
            w_gu = self.gate_up_proj[expert].to(dtype) * self.gate_up_scale[expert]
            gate, up = nn.functional.linear(hidden_states[token], w_gu).chunk(2, dim=-1)
            w_d = self.down_proj[expert].to(dtype) * self.down_scale[expert]
            projected = nn.functional.linear(self.act_fn(gate) * up, w_d)
            result.index_add_(0, token, (projected * top_k_weights[token, slot, None]).to(dtype))
        return result


def packed_linear(weight, quant, bias=None):
    import bitsandbytes as bnb
    out_dim, in_dim = weight.shape
    with torch.device("meta"):
        layer = bnb.nn.Linear4bit(in_dim, out_dim, bias=bias is not None,
                         compute_dtype=quant.bnb_4bit_compute_dtype, quant_type=quant.bnb_4bit_quant_type)
    layer.weight = bnb.nn.Params4bit(weight.contiguous(), requires_grad=False,
                    compress_statistics=quant.bnb_4bit_use_double_quant, quant_type=quant.bnb_4bit_quant_type,
                    module=layer).to("cuda:0")
    if bias is not None:
        layer.bias = nn.Parameter(bias.to("cuda:0"), requires_grad=False)
    layer.quant_state = layer.weight.quant_state
    return layer


@torch.inference_mode()
def load_nf4_text(repo, config, quant, folder, probing):
    """The published expert banks are rank-three parameters, outside the ordinary linear converter."""
    import json
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, GenerationConfig
    from editor_runtime import table_devices

    def fetch(filename):
        return hf_hub_download(repo, filename, cache_dir=str(folder))

    with init_empty_weights():
        tower = AutoModelForCausalLM.from_config(config, attn_implementation="eager" if probing else "sdpa",
                                                  dtype=torch.bfloat16, experts_implementation="eager")
    placement = table_devices(tower)
    expected = set(tower.state_dict())
    by_file = defaultdict(list)
    with open(fetch("model.safetensors.index.json"), encoding="utf8") as stream:
        index = json.load(stream)["weight_map"]
    for raw, filename in index.items():
        if raw.startswith("model.language_model.") or raw == "lm_head.weight":
            by_file[filename].append((raw, raw.replace("model.language_model.", "model.", 1)))
    tables = {}
    for filename, entries in sorted(by_file.items()):
        with safe_open(fetch(filename), framework="pt", device="cpu") as shard:
            for raw, key in entries:
                part = re.fullmatch(r"(.+\.ngram_embedding)\.shard_(\d+)\.weight", key)
                if part:
                    name, index = part[1], int(part[2])
                    table = tower.get_submodule(name)
                    value = shard.get_tensor(raw)
                    if name not in tables:
                        table.weight = nn.Parameter(torch.empty(table.weight.shape, dtype=value.dtype, device="cpu"),
                                                    requires_grad=False)
                        tables[name] = set()
                    width = table.num_embeddings // config.split_ngram_parts
                    if value.shape != (width, table.embedding_dim) or index in tables[name]:
                        raise ValueError("Unexpected PLE shard shape or duplicate index")
                    table.weight[index * width:(index + 1) * width].copy_(value)
                    tables[name].add(index)
                    if len(tables[name]) == config.split_ngram_parts:
                        expected.remove(name + ".weight")
                    continue
                name, field = key.rsplit(".", 1)
                layer = tower.get_submodule(name)
                if key not in expected:
                    raise ValueError(f"Unmapped text checkpoint tensor {key}")
                expected.remove(key)
                if name.endswith(".mlp.experts"):
                    if not isinstance(layer, PackedExperts):
                        layer = PackedExperts(layer.act_fn)
                        tower.set_submodule(name, layer)
                    matrix = shard.get_slice(raw)
                    for i in range(matrix.get_shape()[0]):
                        getattr(layer, field).append(packed_linear(matrix[i], quant))
                elif type(layer) is nn.Linear and field == "weight" and name != "lm_head" and layer.bias is None:
                    tower.set_submodule(name, packed_linear(shard.get_tensor(raw), quant))
                else:
                    set_module_tensor_to_device(tower, key, placement[name], value=shard.get_tensor(raw))
    if expected:
        raise ValueError(f"Incomplete text checkpoint: {sorted(expected)[:8]}")
    for name, buf in list(tower.named_buffers()):
        parent, _, field = name.rpartition(".")
        if buf.device.type == "cpu" and placement.get(parent, "cuda:0") != "cpu":
            setattr(tower.get_submodule(parent), field, buf.to("cuda:0"))
    tower.hf_device_map = placement
    tower.generation_config = GenerationConfig.from_pretrained(repo, cache_dir=str(folder))
    return tower.eval()


def _drop_file_page_cache(path):
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        finally:
            os.close(fd)


@torch.inference_mode()
def load_uma_streamed_text(repo, config, probing):
    """Stream text-only Qwen4 onto unified memory (BF16 PLE/attention + FP8 MoE experts, zero mmap retention)."""
    import gc
    import json
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, GenerationConfig

    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"

    def fetch(filename):
        return hf_hub_download(repo, filename, local_files_only=local_only)

    with init_empty_weights():
        tower = AutoModelForCausalLM.from_config(config, attn_implementation="eager" if probing else "sdpa",
                                                  dtype=torch.bfloat16, experts_implementation="eager")
    expected = set(tower.state_dict())
    by_file = defaultdict(list)
    with open(fetch("model.safetensors.index.json"), encoding="utf8") as stream:
        index = json.load(stream)["weight_map"]
    for raw, filename in index.items():
        if raw.startswith("model.language_model.") or raw == "lm_head.weight":
            by_file[filename].append((raw, raw.replace("model.language_model.", "model.", 1)))
    tables = {}
    for filename, entries in sorted(by_file.items()):
        shard_path = fetch(filename)
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            for raw, key in entries:
                part = re.fullmatch(r"(.+\.ngram_embedding)\.shard_(\d+)\.weight", key)
                if part:
                    name, idx = part[1], int(part[2])
                    table = tower.get_submodule(name)
                    value = shard.get_tensor(raw)
                    if name not in tables:
                        table.weight = nn.Parameter(
                            torch.empty(table.weight.shape, dtype=torch.bfloat16, device="cuda:0"),
                            requires_grad=False,
                        )
                        tables[name] = set()
                    width = table.num_embeddings // config.split_ngram_parts
                    if value.shape != (width, table.embedding_dim) or idx in tables[name]:
                        raise ValueError("Unexpected PLE shard shape or duplicate index")
                    table.weight[idx * width:(idx + 1) * width].copy_(value)
                    del value
                    tables[name].add(idx)
                    if len(tables[name]) == config.split_ngram_parts:
                        expected.remove(name + ".weight")
                    continue
                name, field = key.rsplit(".", 1)
                layer = tower.get_submodule(name)
                if key not in expected:
                    raise ValueError(f"Unmapped text checkpoint tensor {key}")
                expected.remove(key)
                if name.endswith(".mlp.experts"):
                    if not isinstance(layer, FP8PackedExperts):
                        layer = FP8PackedExperts(layer.act_fn, getattr(layer, "num_experts", config.num_experts))
                        tower.set_submodule(name, layer)
                    tensor_cpu = shard.get_tensor(raw)
                    layer.set_bank(field, tensor_cpu)
                    del tensor_cpu
                else:
                    tensor_cpu = shard.get_tensor(raw)
                    set_module_tensor_to_device(tower, key, "cuda:0", value=tensor_cpu)
                    del tensor_cpu
        _drop_file_page_cache(shard_path)
        gc.collect()
    if expected:
        raise ValueError(f"Incomplete text checkpoint: {sorted(expected)[:8]}")
    for name, buf in list(tower.named_buffers()):
        parent, _, field = name.rpartition(".")
        if buf is not None and buf.device.type == "cpu":
            setattr(tower.get_submodule(parent) if parent else tower, field, buf.to("cuda:0"))
    tower.generation_config = GenerationConfig.from_pretrained(repo, local_files_only=local_only)
    torch.cuda.empty_cache()
    return tower.eval()


