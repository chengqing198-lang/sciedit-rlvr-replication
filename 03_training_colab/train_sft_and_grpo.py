"""Cloud LoRA supervised warmup and controlled grouped policy optimization."""
import argparse
from validation_directory import validation_directory
import gc
import importlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
sys.dont_write_bytecode = True

from cloud_common import enable_worker, large_memory_worker
from cloud_common import (AUTHOR, DRIVE, MODEL, TIERS, dataset_tier, gold_files, gold_row, gate0, cloud_gpu, digest, editing_prompt,
                          load_model, read_rows, write_json)

arms = importlib.import_module("sciedit_env.reward_arms")
TARGETS = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
STATE_FILES = ("optimizer.pt","scheduler.pt","rng_state.pth","adapter_config.json","adapter_model.safetensors")


def latest_checkpoint(directory):
    choices = []
    for path in directory.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if not suffix.isdigit() or not all((path/k).is_file() and (path/k).stat().st_size for k in STATE_FILES):
            continue
        try:
            state = json.loads((path/"trainer_state.json").read_text(encoding="utf8"))
            if state["global_step"] == int(suffix):
                choices.append((int(suffix),path))
        except (OSError,ValueError,KeyError):
            continue
    return max(choices)[1] if choices else None


class StopLoss(RuntimeError):
    pass


class ThroughputStopLossCallback:
    def __init__(self,directory,max_step_seconds,clock=perf_counter):
        self.directory = directory
        self.limit = max_step_seconds
        self.clock = clock
        self.step = 0
        self.durations = []

    def stop(self,reason,**details):
        record = dict(status="stopped",step=self.step,reason=reason,**details)
        write_json(self.directory/"STOP_LOSS_TRIGGERED.json",record)
        write_json(self.directory/"heartbeat.json",record)
        raise StopLoss(reason)

    def finite(self,key,value):
        if not math.isfinite(float(value)):
            self.stop("nonfinite",metric=key,observed=str(float(value)))

    def on_train_begin(self,args,state,control,**kwargs):
        self.step = state.global_step
        self.previous = self.clock()
        self.durations.clear()

    def on_step_begin(self,args,state,control,**kwargs):
        self.step = state.global_step+1

    def on_step_end(self,args,state,control,**kwargs):
        now = self.clock()
        elapsed = now-self.previous
        self.previous = now
        self.step = state.global_step
        self.durations.append(elapsed)
        write_json(self.directory/"heartbeat.json",dict(status="training",step=self.step,sec_per_step=elapsed))
        if len(self.durations) == 3:
            average = sum(self.durations[1:3])/2
            if average > self.limit:
                self.stop("step_time",sec_per_step=average,limit=self.limit)

    def on_log(self,args,state,control,logs=None,**kwargs):
        for key,val in (logs or {}).items():
            if any(metric in key for metric in ("loss","reward","grad_norm")):
                self.finite(key,val)


def checked_reward(arm,monitor):
    def reward(prompts,completions,**kwargs):
        values = arm(prompts,completions,**kwargs)
        if len(values) != len(completions):
            raise ValueError("Reward count differs from completion count")
        for value in values:
            monitor.finite("reward",value)
        return values
    reward.__name__ = arm.__name__
    return reward


def load_training_rows(directory,stage="sft",split="train"):
    info = json.loads((directory/"draft_receipt.json").read_text(encoding="utf8"))
    key = "grpo_"+split if stage=="grpo" and "grpo_"+split in info["splits"] else split
    train = info["splits"][key]
    pairs = []
    for relative in train["shards"]:
        for row in read_rows(directory/relative):
            if row["split"] != split or row["journal_code"] not in train["journals"]:
                raise ValueError("Invalid training split membership")
            if row["status"] == "accepted":
                pairs.append(row)
    if not pairs or len(pairs) != train["accepted"]:
        raise ValueError("Training shard count differs from draft receipt")
    return pairs,train["journals"]


def precomputed(directory,tier,stage,split="train"):
    if dataset_tier(directory,tier)!="elite_12k":
        raise ValueError("Precomputed training requires the elite dataset tier")
    path = (gold_files(directory,tier)[split] if stage=="sft" else directory/f"grpo_hard_prompts_{split}.jsonl.gz")
    pairs = []
    for row in read_rows(path):
        gold = row.get("gold_human_text") or row["text"]
        normalized = gold_row(dict(row,text=gold),split)
        source = row["source_text"]
        if row["pub_year"]>2022 or source==gold or gate0.check_invariants(source,gold)[0]:
            raise ValueError("Invalid precomputed pair")
        prompt = row["prompt"]
        if not prompt[-1]["content"].endswith(source):
            raise ValueError("Prompt/source mismatch")
        pairs.append(dict(normalized,draft_text=source,prompt=prompt))
    if not pairs:
        raise ValueError("Empty precomputed input")
    return pairs,sorted({p["journal_code"] for p in pairs})


def training_examples(pairs,stage):
    examples = []
    for p in pairs:
        prompt = p.get("prompt") or editing_prompt(p["draft_text"])
        if stage=="sft":
            examples.append(dict(prompt=prompt,completion=[{"role":"assistant","content":p["gold_text"]}]))
        else:
            examples.append(dict(prompt=prompt,source_text=p["draft_text"],discipline=p["discipline"]))
    return examples


def train_stage(stage,args,pairs,journals,validation):
    torch = cloud_gpu()
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    directory = args.output_dir/("sft" if stage == "sft" else args.arm)
    directory.mkdir(parents=True,exist_ok=True)
    steps = args.sft_steps if stage == "sft" else args.grpo_steps
    large = large_memory_worker(torch)
    identity = dict(stage=stage, large_memory_worker=large,model=MODEL,data=digest(pairs),validation=digest(validation),
                    generations=8 if stage=="grpo" else None,steps=steps,seed=args.seed,
                    arm=args.arm if stage == "grpo" else None,
                    nli=stage == "grpo" and args.arm == "arm3" and args.enable_nli_gate)
    warm = args.output_dir/"sft"
    if stage == "grpo":
        receipt = json.loads((warm/"training_receipt.json").read_text(encoding="utf8"))
        if receipt["status"] != "complete" or receipt["identity"]["data"] != args.warmup_digest:
            raise ValueError("Grouped training requires a completed warmup on the same split")
        identity["warmup"] = digest(receipt)
    done = directory/"training_receipt.json"
    if done.exists():
        receipt = json.loads(done.read_text(encoding="utf8"))
        if receipt["identity"] != identity:
            raise ValueError("Output directory belongs to a different run")
        if receipt["status"] == "complete":
            if not (directory/"adapter_model.safetensors").is_file():
                raise ValueError("Completed adapter is missing from the output directory")
            return
    config_path = directory/"run_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf8")) != identity:
        raise ValueError("Existing checkpoints belong to a different configuration")
    write_json(config_path,identity)
    resume = latest_checkpoint(directory)

    class Monitor(ThroughputStopLossCallback,TrainerCallback):
        pass

    monitor = Monitor(directory,args.max_step_seconds)
    class LossCheck:
        def compute_loss(self,*positional,**kwargs):
            result = super().compute_loss(*positional,**kwargs)
            loss = result[0] if isinstance(result,tuple) else result
            monitor.finite("loss",loss.detach().item())
            return result

    class Supervised(LossCheck,SFTTrainer):
        pass

    class Grouped(LossCheck,GRPOTrainer):
        pass

    set_seed(args.seed)
    model,tok = load_model()
    base = dict(output_dir=str(directory),bf16=True,max_steps=steps,save_steps=args.save_steps,
                save_total_limit=2,logging_steps=1,logging_nan_inf_filter=False,report_to="none",
                optim="adamw_torch", per_device_train_batch_size=(4 if stage == "sft" else 2) if large else 1,per_device_eval_batch_size=(32 if large else 8) if stage=="grpo" else 1,
                eval_strategy="steps",eval_steps=steps,gradient_accumulation_steps=(4 if large else 8) if stage=="grpo" else 2,gradient_checkpointing=not large,
                gradient_checkpointing_kwargs={"use_reentrant":False},seed=args.seed,
                learning_rate=2e-4 if stage == "sft" else 5e-6)
    dataset = Dataset.from_list(training_examples(pairs,stage))
    evaluation = Dataset.from_list(training_examples(validation[:32] if stage == "grpo" else validation,stage))
    if stage == "sft":
        config = SFTConfig(**base,max_length=2048,completion_only_loss=True)
        lora = LoraConfig(r=16,lora_alpha=32,target_modules=TARGETS,task_type="CAUSAL_LM",lora_dropout=.05)
        trainer = Supervised(model=model,args=config,train_dataset=dataset,eval_dataset=evaluation,processing_class=tok,
                             peft_config=lora,callbacks=[monitor])
    else:
        model = PeftModel.from_pretrained(model,str(warm),is_trainable=True)
        if hasattr(model,"enable_input_require_grads"):
            model.enable_input_require_grads()
        if args.arm == "arm1":
            arm = arms.Arm1BlackBoxDetectorReward.fit(pairs,journals)
            write_json(directory/"training_proxy.json",arm.parameters)
        elif args.arm == "arm2":
            arm = arms.Arm2MonotoneShortDelexReward()
        else:
            arm = arms.Arm3SciEditRLVRReward(enable_nli_gate=args.enable_nli_gate)
        config = GRPOConfig(**base,num_generations=8,max_prompt_length=1024,max_completion_length=512,
                            beta=0.,remove_unused_columns=False)
        trainer = Grouped(model=model,args=config,train_dataset=dataset,eval_dataset=evaluation,
                          processing_class=tok,reward_funcs=checked_reward(arm,monitor),callbacks=[monitor])
    try:
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        if trainer.state.global_step != steps:
            raise RuntimeError("Training ended before the configured number of steps")
        trainer.save_model(str(directory))
        write_json(done,dict(**AUTHOR,status="complete",identity=identity,steps=steps,
                             resumed_from=resume.name if resume else None,device=torch.cuda.get_device_name()))
        write_json(directory/"heartbeat.json",dict(status="complete",step=steps))
    except BaseException as exc:
        status = "stopped" if isinstance(exc,StopLoss) else "interrupted"
        write_json(done,dict(**AUTHOR,status=status,identity=identity,
                             step=trainer.state.global_step,reason=str(exc)))
        raise
    finally:
        del trainer,model
        gc.collect()
        torch.cuda.empty_cache()


def validate():
    with validation_directory() as folder:
        for i in (2,10,20):
            cp = folder/f"checkpoint-{i}"
            cp.mkdir()
            if i < 20:
                for k in STATE_FILES:
                    (cp/k).write_bytes(b"fixture")
                write_json(cp/"trainer_state.json",{"global_step":i})
        assert latest_checkpoint(folder).name == "checkpoint-10"
        cb = ThroughputStopLossCallback(folder,2,iter([0,30,33,36]).__next__)
        s = SimpleNamespace(global_step=0)
        cb.on_train_begin(None,s,None)
        try:
            for s.global_step in (1,2,3):
                cb.on_step_end(None,s,None)
            raise AssertionError("Missing throughput stop")
        except StopLoss:
            assert json.loads((folder/"STOP_LOSS_TRIGGERED.json").read_text())["step"] == 3
        text = "Water filled the shallow basin. The basin drained through gravel. The gravel held smooth pebbles."
        for arm in (arms.Arm1BlackBoxDetectorReward(),arms.Arm2MonotoneShortDelexReward(),arms.Arm3SciEditRLVRReward()):
            func = checked_reward(arm,cb)
            prompts = [editing_prompt(text)]*2
            scores = func(prompts,[text,[{"role":"assistant","content":text}]],
                          source_text=[text]*2,discipline=["EcoEnv"]*2,completion_ids=[[],[]],trainer_state=s)
            assert len(scores) == 2 and scores[0] == scores[1] and all(math.isfinite(v) for v in scores)
        for key,value in (("loss",float("nan")),("reward",float("inf"))):
            try:
                cb.on_log(None,s,None,{key:value})
                raise AssertionError("Missing nonfinite stop")
            except StopLoss:
                assert json.loads((folder/"STOP_LOSS_TRIGGERED.json").read_text())["metric"] == key


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("sft","grpo","both"),default="both")
    parser.add_argument("--arm",choices=("arm1","arm2","arm3"),default="arm3")
    parser.add_argument("--input-dir",type=Path,default=DRIVE/"data")
    parser.add_argument("--dataset-tier",choices=TIERS,default="auto")
    parser.add_argument("--use-precomputed-prompts",action="store_true")
    parser.add_argument("--draft-dir",type=Path)
    parser.add_argument("--output-dir",type=Path,default=DRIVE/"training")
    parser.add_argument("--sft-steps",type=int,default=100)
    parser.add_argument("--grpo-steps",type=int,default=100)
    parser.add_argument("--save-steps",type=int,default=10)
    parser.add_argument("--max-step-seconds",type=float,default=120.)
    parser.add_argument("--seed",type=int,default=8)
    parser.add_argument("--enable-nli-gate",action="store_true")
    parser.add_argument("--dry-run-validate",action="store_true")
    parser.add_argument("--dgx-spark", action="store_true")
    parser.add_argument("--smoke-5min", action="store_true")
    args = parser.parse_args(argv)
    enable_worker(args)
    if args.smoke_5min:
        args.sft_steps = args.grpo_steps = 4
    if min(args.sft_steps,args.grpo_steps,args.save_steps) < 1 or not math.isfinite(args.max_step_seconds) or args.max_step_seconds <= 0:
        parser.error("Step counts and time limit must be finite and positive")
    if args.dry_run_validate:
        validate()
        if args.draft_dir is not None:
            load_training_rows(args.draft_dir)
        print(json.dumps(dict(valid=True,arms=3,mode="offline")))
        return
    cloud_gpu()
    def load(stage,split="train"):
        if args.use_precomputed_prompts:
            return precomputed(args.input_dir,args.dataset_tier,stage,split)
        return load_training_rows(args.draft_dir or DRIVE/"drafts",stage,split)
    warm,journals = load("sft")
    if args.smoke_5min:
        warm = warm[:48]
    args.warmup_digest = digest(warm)
    for stage in (("sft","grpo") if args.stage == "both" else (args.stage,)):
        pairs,journals = (warm,journals) if stage=="sft" else load(stage)
        validation,_ = load(stage,"val")
        if args.smoke_5min:
            pairs, validation = pairs[:48], validation[:24]
        for key in ("passage_id","gold_text"):
            if {p[key] for p in pairs} & {p[key] for p in validation}:
                raise ValueError("Training and validation overlap")
        train_stage(stage,args,pairs,journals,validation)


if __name__ == "__main__":
    main()
