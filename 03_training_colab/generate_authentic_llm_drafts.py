"""Generate invariant-preserving scientific drafts with resumable split-specific shards."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
from cloud_common import enable_worker, large_memory_worker
from cloud_common import (AUTHOR, DRIVE, MODEL, TIERS, dataset_tier, gold_files, atomic_text, cloud_gpu, digest, gate0, gold_row,
                          load_model, nli, read_rows, stratified_cap, write_json)

INSTRUCTION = ("Rewrite the scientific passage in smooth, conventional academic prose. "
               "Keep every fact, number, unit, statistical relation and citation unchanged. "
               "Keep approximately the same length and at least three sentences. "
               "Return only the replacement paragraph.\n\n")


def draw(model, tok, texts, max_tokens):
    import torch
    messages = [[{"role":"user","content":INSTRUCTION+t}] for t in texts]
    prompts = [tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
    batch = tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
    if batch.input_ids.shape[1]+max_tokens > model.config.max_position_embeddings:
        raise ValueError("Passage exceeds the model context")
    with torch.inference_mode():
        tokens = model.generate(**batch,max_new_tokens=max_tokens,do_sample=True,temperature=.8,
                                top_p=.95,pad_token_id=tok.pad_token_id)
    return tok.batch_decode(tokens[:,batch.input_ids.shape[1]:],skip_special_tokens=True)


def sample(rows, generator, attempts, entailment=None):
    pending = list(range(len(rows)))
    result = [dict(r,status="rejected",draft_text=None) for r in rows]
    for attempt in range(1,attempts+1):
        texts = [rows[i]["gold_text"] for i in pending]
        retry = []
        for idx,draft in zip(pending,generator(texts),strict=True):
            draft = draft.strip()
            gold = rows[idx]["gold_text"]
            reasons,_ = gate0.check_invariants(gold,draft,nli=entailment)
            if draft == gold:
                reasons.append("verbatim_copy")
            result[idx].update(attempts=attempt,failure_reasons=reasons)
            if reasons:
                retry.append(idx)
            else:
                result[idx].update(status="accepted",draft_text=draft)
        pending = retry
        if not pending:
            break
    return result


def input_splits(directory,tier="auto",max_rows_per_split=None,max_val_rows=None,seed=20261204):
    splits = {s:[gold_row(r,s) for r in read_rows(file)] for s,file in gold_files(directory,tier).items()}
    if any(not rows for rows in splits.values()):
        raise ValueError("Both input splits must contain gold passages")
    # A validation paper may come from a training journal. Passage identities
    # and source texts must remain disjoint, and fitting consumes only train rows.
    for key in ("passage_id","gold_text"):
        if {r[key] for r in splits["train"]} & {r[key] for r in splits["val"]}:
            raise ValueError(f"Training/validation overlap in {key}")
    for rows in splits.values():
        if len({r["passage_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate passage identifiers within split")
    if dataset_tier(directory,tier)=="elite_12k":
        for s in ("train","val"):
            splits["grpo_"+s] = [gold_row(dict(r,text=r["gold_human_text"]),s) for r in
                                 read_rows(directory/f"grpo_hard_prompts_{s}.jsonl.gz")]
    for key in list(splits):
        cap = max_val_rows if key.endswith("val") else max_rows_per_split
        splits[key] = stratified_cap(splits[key], cap, seed=seed)
    return splits


def generate(args,splits):
    torch = cloud_gpu()
    if args.batch_size is None:
        upper = torch.cuda.get_device_name().upper()
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        args.batch_size = 64 if (large_memory_worker(torch) or ("A100" in upper and vram_gib >= 70)) else (32 if "A100" in upper else 16)
    model = tok = None
    entailment = nli.EntailmentGate() if args.enable_nli_gate else None
    config = dict(model=MODEL,attempts=args.attempts,max_tokens=args.max_new_tokens,
                  enable_nli_gate=args.enable_nli_gate,
                  max_rows_per_split=getattr(args,"max_rows_per_split",None),
                  max_val_rows=getattr(args,"max_val_rows",None),
                  batch_size=args.batch_size,shard_size=args.shard_size,prompt=INSTRUCTION,seed=args.seed)
    manifest = dict(**AUTHOR,config=config,splits={})
    reusable_cache = {}
    for split,rows in splits.items():
        shards = []
        accepted = 0
        for start in range(0,len(rows),args.shard_size):
            block = rows[start:start+args.shard_size]
            key = digest([config,block])
            relative = f"{split}/shard-{start:07d}-{key[:16]}.jsonl"
            path = args.output_dir/relative
            if path.exists():
                out = list(read_rows(path))
                if len(out) != len(block) or any(
                    any(saved.get(k) != v for k,v in source.items()) for source,saved in zip(block,out)
                ):
                    raise ValueError(f"Inconsistent committed shard {relative}")
            else:
                out = [None]*len(block)
                missing_idx = []
                for pos, src_row in enumerate(block):
                    cached_hit = reusable_cache.get((src_row["passage_id"], src_row["split"]))
                    if cached_hit is not None:
                        out[pos] = dict(src_row, status=cached_hit["status"], draft_text=cached_hit["draft_text"],
                                        attempts=cached_hit["attempts"], failure_reasons=cached_hit["failure_reasons"])
                    else:
                        missing_idx.append(pos)
                if missing_idx:
                    if model is None:
                        model,tok = load_model()
                        model.eval()
                    torch.manual_seed((args.seed+int(key[:8],16)) % (2**32))
                    todo = [block[pos] for pos in missing_idx]
                    generated = []
                    for i in range(0,len(todo),args.batch_size):
                        generated.extend(sample(todo[i:i+args.batch_size],
                                                lambda texts:draw(model,tok,texts,args.max_new_tokens),args.attempts,entailment))
                    for pos, gen_row in zip(missing_idx, generated, strict=True):
                        out[pos] = gen_row
                atomic_text(path,"".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in out))
            for r in out:
                reusable_cache[(r["passage_id"], r["split"])] = r
            accepted += sum(r["status"] == "accepted" for r in out)
            shards.append(relative)
            write_json(args.output_dir/"heartbeat.json",dict(split=split,committed=start+len(block),
                       accepted=accepted,rejected=start+len(block)-accepted))
        if not accepted:
            raise RuntimeError(f"No accepted drafts in {split}")
        manifest["splits"][split] = dict(shards=shards,accepted=accepted,rejected=len(rows)-accepted,
                                         journals=sorted({r["journal_code"] for r in rows}))
    write_json(args.output_dir/"draft_receipt.json",manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path)
    parser.add_argument("--output-dir",type=Path,default=DRIVE/"drafts")
    parser.add_argument("--batch-size",type=int)
    parser.add_argument("--dataset-tier",choices=TIERS,default="auto")
    parser.add_argument("--max-rows-per-split",type=int,default=2400)
    parser.add_argument("--max-val-rows",type=int,default=600)
    parser.add_argument("--shard-size",type=int,default=64)
    parser.add_argument("--attempts",type=int,default=2)
    parser.add_argument("--max-new-tokens",type=int,default=448)
    parser.add_argument("--seed",type=int,default=8)
    parser.add_argument("--dry-run-validate",action="store_true")
    parser.add_argument("--enable-nli-gate",action="store_true")
    parser.add_argument("--dgx-spark", action="store_true")
    parser.add_argument("--smoke-5min", action="store_true")
    args = parser.parse_args(argv)
    enable_worker(args)
    if args.smoke_5min:
        args.max_rows_per_split, args.max_val_rows = 48, 24
    if min(1 if args.batch_size is None else args.batch_size,args.shard_size,args.attempts,args.max_new_tokens) < 1:
        parser.error("Counts must be positive")
    if args.dry_run_validate:
        text = ("Rain filled the shallow basin. Water drained through the gravel. "
                "The gravel held five smooth pebbles.")
        row = gold_row(dict(text=text,journal_code="fixture",discipline="EcoEnv"),"train")
        attempt = iter([[text],[text.replace("shallow","narrow")]])
        mock = nli.EntailmentGate(lambda a,b:(1.,0.)) if args.enable_nli_gate else None
        result = sample([row],lambda _:next(attempt),2,mock)[0]
        assert result["status"] == "accepted" and result["attempts"] == 2
        if args.input_dir is not None:
            input_splits(args.input_dir,args.dataset_tier,args.max_rows_per_split,args.max_val_rows)
        print(json.dumps(dict(valid=True,model=MODEL,mode="offline",max_rows_per_split=args.max_rows_per_split)))
        return
    cloud_gpu()
    if args.input_dir is None:
        args.input_dir = DRIVE/"data"
    generate(args,input_splits(args.input_dir,args.dataset_tier,args.max_rows_per_split,args.max_val_rows))


if __name__ == "__main__":
    main()
