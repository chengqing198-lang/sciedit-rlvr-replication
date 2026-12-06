"""Cloud text generation with a reusable manuscript prefix and host-resident lookup tables."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import copy
import gc
from pathlib import Path

import torch
from extension_common import MODEL, require_host

CONTEXT = 32768


class ContextOverflow(ValueError):
    pass


class Editor:
    def __init__(self, tokenizer, model=None, engine=None):
        self.tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        self.model = model
        self.engine = engine
        self.prefix_text = self.prefix_cache = self.rolling_cache = None
        self.prefix_ids = []
        self.rolling_ids = []

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def prefill(self, batch, start, end, cache):
        step = 2048 if getattr(self, "backend", None) == "native_bf16" else 512
        for left in range(start, end, step):
            right = min(end, left + step)
            options = {"past_key_values": cache} if cache is not None else {}
            output = self.model(input_ids=batch[:, left:right], use_cache=True, logits_to_keep=1,
                                attention_mask=torch.ones_like(batch[:, :right]), **options)
            cache = getattr(output, "cache", None)
            if cache is None:
                cache = output.past_key_values
        return cache

    @torch.inference_mode()
    def __call__(self, prefix, request, paragraph, attempt):
        text = self.tokenizer.apply_chat_template([dict(role="user", content=prefix + request)],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        source_length = self.count(paragraph)
        available = CONTEXT - len(ids)
        if available < max(32, int(.8 * source_length)):
            raise ContextOverflow(f"{len(ids)} prompt tokens leave {available} for a {source_length}-token paragraph")
        budget = min(4096, available, max(128, int(1.6 * source_length) + 64))
        if self.engine is not None:
            from vllm import SamplingParams
            result = self.engine.generate([{"prompt_token_ids": ids}],
                        SamplingParams(max_tokens=budget, temperature=0, detokenize=False), use_tqdm=False)
            return self.tokenizer.decode(result[0].outputs[0].token_ids, skip_special_tokens=True).strip()
        device = self.model.get_input_embeddings().weight.device
        batch = torch.tensor([ids], device=device)
        args = {}
        if prefix:
            # Verify the token boundary after chat templating, including any BPE merge.
            if prefix != self.prefix_text:
                self.prefix_cache = self.rolling_cache = None
                cut = text.index(prefix) + len(prefix)
                prefix_ids = self.tokenizer.encode(text[:cut], add_special_tokens=False)
                n = next((i for i, (a, b) in enumerate(zip(ids, prefix_ids)) if a != b), len(prefix_ids))
                self.prefix_ids = ids[:n]
                self.prefix_cache = self.prefill(batch, 0, n, None)
                self.prefix_text = prefix
                self.rolling_ids = list(self.prefix_ids)
                self.rolling_cache = copy.deepcopy(self.prefix_cache)
            if ids[:len(self.prefix_ids)] != self.prefix_ids:
                raise ValueError("Chat template changed the shared prefix")
            edit_pos = request.rfind("\nEdit P")
            if edit_pos > 0 and self.rolling_cache is not None:
                stable_cut = text.index(prefix) + len(prefix) + edit_pos + 1
                stable_probe = self.tokenizer.encode(text[:stable_cut], add_special_tokens=False)
                m = min(len(ids) - 1, next((i for i, (a, b) in enumerate(zip(ids, stable_probe)) if a != b), len(stable_probe)))
                if m >= len(self.rolling_ids) and ids[:len(self.rolling_ids)] == self.rolling_ids:
                    if m > len(self.rolling_ids):
                        self.rolling_cache = self.prefill(batch, len(self.rolling_ids), m, self.rolling_cache)
                        self.rolling_ids = ids[:m]
                else:
                    self.rolling_ids = list(self.prefix_ids)
                    self.rolling_cache = copy.deepcopy(self.prefix_cache)
                    if m > len(self.rolling_ids):
                        self.rolling_cache = self.prefill(batch, len(self.rolling_ids), m, self.rolling_cache)
                        self.rolling_ids = ids[:m]
            start = len(self.rolling_ids) if self.rolling_cache is not None else len(self.prefix_ids)
            cache = copy.deepcopy(self.rolling_cache if self.rolling_cache is not None else self.prefix_cache)
        else:
            start = 0
            cache = None
        if len(ids) - start > 512:
            cache = self.prefill(batch, start, len(ids) - 1, cache)
        if cache is not None:
            args["past_key_values"] = cache
        output = self.model.generate(input_ids=batch, attention_mask=torch.ones_like(batch),
                        max_new_tokens=budget, use_cache=True, do_sample=False, **args)
        return self.tokenizer.decode(output[0, len(ids):], skip_special_tokens=True).strip()


def host_tables(model):
    return [name for name, module in model.named_modules() if isinstance(module, torch.nn.Embedding)
            and any(word in name.lower() for word in ("ple.", "engram", "ngram_embedding"))]


def table_devices(model):
    names = host_tables(model)
    if not names:
        raise ValueError("Checkpoint exposes no per-layer lookup table")
    # Assign every leaf with owned weights. A parent-wide accelerator hook would stage the large table.
    return {name: ("cpu" if name in names else "cuda:0") for name, module in model.named_modules()
            if any(True for _ in module.parameters(recurse=False)) or any(True for _ in module.buffers(recurse=False))}


def pin_tables(model):
    from accelerate.hooks import remove_hook_from_module
    for name in host_tables(model):
        table = model.get_submodule(name)
        hook = getattr(table, "_hf_hook", None)
        if hook is not None:
            weights = hook.weights_map["weight"] if table.weight.is_meta else table.weight
            remove_hook_from_module(table)
            table.weight = torch.nn.Parameter(weights.detach().cpu(), requires_grad=False)
        if table.weight.device.type != "cpu":
            raise RuntimeError(f"Host placement missing for {name}")


def resolve_backend(backend, total):
    if backend == "auto":
        return "native_bf16" if total >= 90 * 2**30 or os.environ.get("PAPER8_DGX_SPARK") == "1" else "unsloth"
    return backend


def native_editor(model_id, probing):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    config = AutoConfig.from_pretrained(model_id, local_files_only=local_only) if local_only else AutoConfig.from_pretrained(model_id)
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else None
    if text_cfg is not None and getattr(text_cfg, "split_ngram_parts", None):
        from huggingface_hub import snapshot_download
        from nf4_text import load_uma_streamed_text
        snap = Path(snapshot_download(model_id, local_files_only=local_only))
        model = load_uma_streamed_text(model_id, text_cfg, probing)
        tokenizer = AutoTokenizer.from_pretrained(str(snap / "tokenizer-compat"), use_fast=True)
    else:
        factory = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
        options = dict(dtype=torch.bfloat16, device_map={"": "cuda:0"},
                       attn_implementation="eager" if probing else "sdpa")
        model = factory.from_pretrained(model_id, **options)
        inner = getattr(model, "model", None)
        if inner is not None and getattr(inner, "visual", None) is not None and not hasattr(inner.visual, "_mock_name"):
            inner.visual = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat", use_fast=True)
    editor = Editor(tokenizer, model.eval())
    editor.backend = "native_bf16"
    editor.model_id = model_id
    editor.model_revision = getattr(config, "_commit_hash", None)
    return editor


def load_qwen4_global_editor(model_id=None, backend="auto", offload_folder=None, probing=False):
    require_host()
    target = 26_000_000_000
    total = torch.cuda.get_device_properties(0).total_memory
    backend = resolve_backend(backend, total)
    model_id = model_id or ("Qwen/Qwen4-35B-A3B" if backend == "native_bf16" else MODEL)
    if backend == "native_bf16":
        return native_editor(model_id, probing)
    torch.cuda.set_per_process_memory_fraction(target / total)
    folder = Path(offload_folder or "/content/qwen4_offload")
    folder.mkdir(parents=True, exist_ok=True)
    if backend == "vllm":
        if probing:
            raise ValueError("Forward probes need a PyTorch model")
        from vllm import LLM
        from transformers import AutoTokenizer
        engine = LLM(model=model_id, max_model_len=CONTEXT, enable_prefix_caching=True,
                     gpu_memory_utilization=target / total, quantization="bitsandbytes",
                     dtype="bfloat16", max_num_seqs=1, language_model_only=True, skip_tokenizer_init=True)
        editor = Editor(AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat"), engine=engine)
        editor.backend = backend
        return editor
    if backend == "unsloth":
        try:
            from unsloth import FastModel
        except ImportError:
            backend = "transformers"
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig
    config = AutoConfig.from_pretrained(model_id)
    text_config = config.get_text_config()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                    llm_int8_enable_fp32_cpu_offload=True)
    if backend == "unsloth":
        from accelerate import init_empty_weights
        from transformers import AutoModelForImageTextToText
        with init_empty_weights():
            schema = AutoModelForImageTextToText.from_config(config)
        placement = table_devices(schema)
        del schema
        options = dict(attn_implementation="eager") if probing else {}
        try:
            model, _ = FastModel.from_pretrained(model_name=model_id, max_seq_length=CONTEXT,
                                dtype=torch.bfloat16, load_in_4bit=True, device_map=placement,
                                offload_folder=str(folder), trust_remote_code=True, **options)
            FastModel.for_inference(model)
            pin_tables(model)
        except (ImportError, ValueError, NotImplementedError, torch.OutOfMemoryError, RuntimeError) as exc:
            print(f"Primary loader unavailable ({type(exc).__name__}: {exc}); loading streamed NF4.", flush=True)
            model = None
            backend = "transformers"
    if backend == "transformers":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        from nf4_text import load_nf4_text
        model = load_nf4_text(model_id, text_config, quant, folder, probing)
    elif backend != "unsloth":
        raise ValueError(f"Unknown backend {backend}")
    if not host_tables(model) or torch.cuda.max_memory_allocated() >= target:
        raise RuntimeError("Text model exceeds the requested placement or memory budget")
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat", use_fast=True)
    editor = Editor(tokenizer, model.eval())
    editor.backend = backend
    editor.model_revision = getattr(config, "_commit_hash", None)
    return editor
