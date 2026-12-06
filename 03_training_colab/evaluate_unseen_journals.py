"""Generate blind rewrites with a completed cloud adapter, keeping references out of prompts."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
from cloud_common import enable_worker, large_memory_worker
from cloud_common import DRIVE, cloud_gpu, dataset_tier, editing_prompt, load_model, read_rows, stratified_cap, TIERS


def inputs(directory,tier,max_unseen_rows=None,max_counterfactual_rows=None):
    sources = [("counterfactual","real_counterfactual_eval_pairs.jsonl.gz","pair_id","llm_text",max_counterfactual_rows)]
    if dataset_tier(directory,tier)=="elite_12k":
        sources.insert(0,("unseen","eval_unseen_journal_hard_2000.jsonl.gz","passage_id","source_text",max_unseen_rows))
    for label,name,key,field,cap in sources:
        bucket = []
        for row in read_rows(directory/name):
            if label=="unseen" and row["split"]!="test_unseen_journal":
                raise ValueError("Invalid blind split")
            bucket.append(dict(id=row[key],dataset=label,source=row[field],discipline=row["discipline"],
                               section_role=row["section_role"],journal_code=row["journal_code"]))
        for item in stratified_cap(bucket, cap):
            yield item


def evaluate(directory,tier,adapter,output,max_unseen_rows=1200,max_counterfactual_rows=600,batch_size=None):
    rows = list(inputs(directory,tier,max_unseen_rows,max_counterfactual_rows))
    evaluate_rows(rows, adapter, output, batch_size)


def evaluate_rows(rows, adapter, output, batch_size=None):
    if not rows:
        raise ValueError("Empty evaluation cohort")
    if output.is_file() and [(r["id"],r["arm"]) for r in read_rows(output)] == [(r["id"],adapter.name) for r in rows]:
        return
    torch = cloud_gpu()
    from peft import PeftModel
    model,tok = load_model()
    peft_model = PeftModel.from_pretrained(model,str(adapter))
    model = (peft_model.merge_and_unload() if hasattr(peft_model,"merge_and_unload") else peft_model).eval()
    limit = model.config.max_position_embeddings
    if batch_size is None:
        batch_size = 48 if large_memory_worker(torch) else (32 if "A100" in torch.cuda.get_device_name().upper() else 16)

    def rewrite_one(text):
        prompt = tok.apply_chat_template(editing_prompt(text),tokenize=True,add_generation_prompt=True,
                                         return_tensors="pt").to(model.device)
        budget = max(160,int(1.30*len(tok.encode(text,add_special_tokens=False)))+64)
        if prompt.shape[1]+budget>limit:
            parts = text.split("\n\n")
            if len(parts)<2:
                raise ValueError("Blind paragraph exceeds model context")
            return "\n\n".join(rewrite_one(p) for p in parts if p.strip())
        with torch.inference_mode():
            ids = model.generate(prompt,attention_mask=torch.ones_like(prompt),do_sample=False,
                                 max_new_tokens=budget,pad_token_id=tok.pad_token_id)
        result = tok.decode(ids[0,prompt.shape[1]:],skip_special_tokens=True).strip()
        return result or text.strip()

    def rewrite_batch(texts):
        if any("\n\n" in t and len(t.split()) > 600 for t in texts):
            return [rewrite_one(t) for t in texts]
        prompts = [tok.apply_chat_template(editing_prompt(t),tokenize=False,add_generation_prompt=True) for t in texts]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        max_words = max(len(t.split()) for t in texts)
        budget = min(576, max(192, int(1.8 * max_words) + 64))
        if enc.input_ids.shape[1] + budget > limit:
            return [rewrite_one(t) for t in texts]
        with torch.inference_mode():
            ids = model.generate(**enc, do_sample=False, max_new_tokens=budget, pad_token_id=tok.pad_token_id)
        decoded = tok.batch_decode(ids[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return [d.strip() or orig.strip() for d, orig in zip(decoded, texts, strict=True)]

    outputs = [None] * len(rows)
    short_idx = []
    for idx, r in enumerate(rows):
        t = r["source"]
        if "\n\n" in t and len(t.split()) > 600:
            outputs[idx] = rewrite_one(t)
        else:
            short_idx.append(idx)
    short_idx.sort(key=lambda idx: len(rows[idx]["source"]))
    for start in range(0, len(short_idx), batch_size):
        chunk_idx = short_idx[start:start+batch_size]
        rewrites = rewrite_batch([rows[idx]["source"] for idx in chunk_idx])
        for idx, text_out in zip(chunk_idx, rewrites, strict=True):
            outputs[idx] = text_out

    output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile("w",dir=output.parent,encoding="utf8",delete=False) as stream:
        temp = Path(stream.name)
        try:
            for row, text_out in zip(rows, outputs, strict=True):
                payload = {k: v for k, v in row.items() if k != "source"}
                payload["rewrite"] = text_out
                payload["arm"] = adapter.name
                stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            stream.close()
            temp.replace(output)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=DRIVE/"data")
    parser.add_argument("--dataset-tier",choices=TIERS,default="auto")
    parser.add_argument("--max-unseen-rows",type=int,default=1200)
    parser.add_argument("--max-counterfactual-rows",type=int,default=600)
    parser.add_argument("--batch-size",type=int)
    parser.add_argument("--adapter",type=Path,required=True)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--dgx-spark", action="store_true")
    args = parser.parse_args()
    enable_worker(args)
    if args.prompts:
        evaluate_rows(list(read_rows(args.prompts)),args.adapter,args.output,args.batch_size)
    else:
        evaluate(args.input_dir,args.dataset_tier,args.adapter,args.output,
             args.max_unseen_rows,args.max_counterfactual_rows,args.batch_size)
