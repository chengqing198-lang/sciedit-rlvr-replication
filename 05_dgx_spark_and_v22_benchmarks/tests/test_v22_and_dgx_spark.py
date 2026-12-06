"""CPU parity, cohort provenance, hardware dispatch and staged-byte contracts."""
import gzip
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for directory in (HERE, ROOT, ROOT/"04_qwen4_global_and_mech_interp", ROOT/"03_training_colab"):
    sys.path.insert(0,str(directory))
import numpy as np
import torch
import dgx_preflight as preflight
import editor_runtime as editors
import external_goldmine_eval as ext
import hybrid_cusum_eval as hybrid
import stage_dgx_bundle as stage
from validation_directory import validation_directory

torch.set_num_threads(1)


class Benchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ext.detector(ext.REFERENCE)

    @torch.no_grad()
    def test_routing_boundaries_against_frozen_components(self):
        r = self.model
        for n in (3,4,24,25,48,71,72,100):
            text = " ".join(f"River water reached sampling station {i} after rainfall." for i in range(n))
            features = r.features(text,"EarthHydro","Results")
            args = r.wild_inputs(features)
            scores = r.score(text,"EarthHydro","Results")
            self.assertEqual(scores["n_sentences"],n)
            wild = r.wild(*args).item()
            scalar = r.runtime.scalar_logits(r.bundle["stack_3comp"]["scalar_forest"],
                     [r.v22.prefix_scalar_features(features.seq[:,:n].tolist(),n)]).item() if n<72 else 0.
            stack = 0.
            if n>24:
                _,uniform,stack = r.runtime._dual_scores(features,args,r.bundle,r.wild,r.uniform,r.matched)
                self.assertEqual(scores["uniform_probability"],uniform)
                self.assertEqual(scores["stack_probability"],stack)
            if n<=24:
                self.assertIsNone(scores["stack_probability"])
                with patch.object(r.rhythm,"interpolate",side_effect=AssertionError), patch.object(
                        r.uniform,"forward",side_effect=AssertionError):
                    self.assertEqual(r.score(text)["route_branch"],"short_discrete_le24")
            else:
                self.assertEqual(scores["route_branch"],"blend_25_71" if n<72 else "stack_ge72")
            z = float(torch.logit(torch.tensor(stack,dtype=torch.double))) if n>24 else 0.
            ref = r.v22.route_probability(n,wild,scalar,z,stack,r.params)
            self.assertAlmostEqual(scores["v22_probability"],ref,places=11)
            for pct in (1,5):
                flag = scores[f"flagged_{pct}pct_fpr"]
                if n<4:
                    self.assertIsNone(flag)
                else:
                    self.assertEqual(flag,ref>r.v22.cutoff(n,r.params,pct))

    def test_cusum_peak_against_exhaustive_scan(self):
        m = self.model
        text = "Cold water entered the basin. "*5+"Suspended sediments accumulated along the deeper western bank. "*5
        f = m.features(text,"EarthHydro","Discussion")
        x,mask,w = m.wild_inputs(f)
        with torch.no_grad():
            states = m.wild.sentence_states(x,mask)[0,:,:10].T.double().numpy()
        scan = [np.linalg.norm(states[:t].mean(0)-states[t:].mean(0))*(t*(10-t)/10)**.5 for t in range(2,9)]
        loc = m.localize_cusum(text,"EarthHydro","Discussion")
        self.assertEqual(loc["cusum"],(2+np.argmax(scan))/10)
        self.assertAlmostEqual(loc["cusum_max_stat"],max(scan),places=10)

    def test_hybrid_cohort_and_identity(self):
        split = self.model.rhythm.split_sentences
        rows = hybrid.build_hybrid_benchmark(ROOT/"data",ext.REFERENCE,split)
        self.assertEqual(len({r["source"] for r in rows}),200)
        self.assertEqual(rows[:2],hybrid.build_hybrid_benchmark(ROOT/"data",ext.REFERENCE,split,2))
        for r in rows:
            k,m = r["human_prefix_sentences"],r["continuation_sentences"]
            self.assertTrue(3<=k<=6 and 3<=m<=6 and r["pub_year"]<2023)
            self.assertEqual(r["true_split"],k/(k+m))
            self.assertEqual(" ".join(split(r["source"])[:k]),r["human_prefix"])
        r = rows[0]
        metrics = hybrid.evaluate(r,r["source"],self.model,importlib.import_module("sciedit_env").SciEditEnv())
        self.assertEqual((metrics["human_prefix_preservation"],metrics["cusum_peak_reduction"],metrics["v22_prob_delta"]),(1,0,0))

    def test_toefl_live_probabilities_and_flags(self):
        replay,_ = ext.replay(ext.REFERENCE)
        rows = ext.toefl(ext.REFERENCE)
        self.assertEqual(len(rows),91)
        for r in rows:
            for name,text in r["arms"].items():
                live = self.model.score(text,"EconSoc")
                expected = replay(text)
                self.assertAlmostEqual(live["v22_probability"],expected["v22_probability"],delta=1e-4)
                for pct in (1,5):
                    flag = f"flagged_{pct}pct_fpr"
                    self.assertEqual(live[flag],expected[flag])
                    if name=="human" and live["n_sentences"]>=4:
                        self.assertFalse(live[flag])

    def test_revision_cohorts_and_firewall(self):
        split = self.model.rhythm.split_sentences
        for mode in ("training","sft","grpo","replay",""):
            with self.assertRaises(PermissionError):
                ext.pararev(ext.REFERENCE,mode,split)
        with patch.dict(os.environ,PAPER8_RUN_CONTEXT="replay"), self.assertRaises(PermissionError):
            ext.pararev(ext.REFERENCE,ext.LICENSE_FIREWALL,split)
        self.assertEqual(len(ext.pararev(ext.REFERENCE,ext.LICENSE_FIREWALL,split)),397)
        intents = {i for r in ext.iterater(ext.REFERENCE) for i in r["intents"]}
        self.assertEqual(intents,ext.INTENTS)
        rows,metrics = ext.beemo(ext.REFERENCE)
        self.assertEqual(len(rows),940)
        self.assertEqual(set(rows[0]["arms"]),set(ext.ARMS))
        self.assertEqual(len(metrics),4700)
        r = rows[0]
        scores = ext.score_arm(importlib.import_module("sciedit_env").SciEditEnv(), self.model,r,r["source"])
        self.assertEqual((scores["delta_distance"],scores["delta_iqr"],scores["anchors_preserved"]),(0,0,True))
        self.assertNotIn("arms",next(ext.prompts(rows)))

    def test_candidate_join_rejects_missing_and_duplicate_ids(self):
        rows = [dict(id="a"),dict(id="b")]
        with validation_directory() as folder:
            p = folder/"candidates.jsonl"
            first = dict(id="a",arm="arm3",rewrite="Output")
            def save(items):
                p.write_text("\n".join(map(json.dumps,items)),encoding="utf8")
            save([first])
            with self.assertRaises(ValueError):
                ext.load_edits([p],rows)
            save([first,first])
            with self.assertRaises(ValueError):
                ext.load_edits([p],rows)
            save([first,dict(first,id="b")])
            self.assertEqual(set(ext.load_edits([p],rows)["sciedit_arm3_edits"]),{"a","b"})


class Deployment(unittest.TestCase):
    def test_hardware_profiles_and_rejection(self):
        simulated = preflight.hardware(True)
        self.assertEqual((simulated["sm"],simulated["gb10"],simulated["device_memory_gib"]),("sm_121",True,128))
        guard = importlib.import_module("sciedit_env.nli_gate")
        fake = Mock()
        with patch.dict(sys.modules,torch=fake),patch.dict(os.environ,PAPER8_CLOUD_JOB="1"):
            with patch.object(guard.os,"name","nt"), self.assertRaises(RuntimeError):
                guard.require_cloud_gpu()
            for cap in ((8,0),(8,9),(9,0),(12,0),(12,1)):
                fake.cuda.get_device_capability.return_value=cap
                # Use the explicit job marker so this test does not consult the host filesystem.
                with patch.object(guard.os,"name","posix"), patch.object(guard.platform,"system",return_value="Linux"), patch.object(
                        guard.platform,"machine",return_value="aarch64"),patch.object(guard,"Path",return_value=Mock()):
                    self.assertIs(guard.require_cloud_gpu(),fake)
        with self.assertRaises(RuntimeError):
            preflight.validate_device(dict(simulated,bf16=False))

    def test_native_training_configuration(self):
        import train_sft_and_grpo as training
        hardware = Mock()
        hardware.cuda.get_device_properties.return_value.total_memory = 128*2**30
        hardware.cuda.get_device_name.return_value = "NVIDIA GB10"
        configurations = []
        class Trainer:
            def __init__(self, model, args, **kwargs):
                self.state = SimpleNamespace(global_step=0)
                self.args = args
                configurations.append(args)

            def train(self, resume_from_checkpoint):
                self.state.global_step = self.args.max_steps

            def save_model(self, path):
                pass
        replacements = dict(
            datasets=SimpleNamespace(Dataset=SimpleNamespace(from_list=list)),
            transformers=SimpleNamespace(TrainerCallback=object,set_seed=lambda seed:None),
            peft=SimpleNamespace(LoraConfig=Mock(),PeftModel=Mock()),
            trl=SimpleNamespace(GRPOConfig=SimpleNamespace,SFTConfig=SimpleNamespace,
                                SFTTrainer=Trainer,GRPOTrainer=Trainer))
        pairs = [dict(draft_text="Draft text.",gold_text="Edited text.",discipline="BioMed")]
        with validation_directory() as folder, patch.dict(sys.modules,replacements), patch.object(
                training,"cloud_gpu",return_value=hardware), patch.object(training,"load_model",return_value=(Mock(),Mock())):
            args = SimpleNamespace(output_dir=folder,sft_steps=4,grpo_steps=4,seed=8,arm="arm3",enable_nli_gate=False,
                                   warmup_digest=training.digest(pairs),max_step_seconds=120,save_steps=4)
            for stage_name in ("sft","grpo"):
                training.train_stage(stage_name,args,pairs,["journal"],pairs)
        self.assertEqual([(c.per_device_train_batch_size,c.gradient_accumulation_steps) for c in configurations],
                         [(4,2),(2,4)])
        self.assertTrue(all(c.bf16 and not c.gradient_checkpointing for c in configurations))
        self.assertEqual(configurations[1].num_generations,8)

    def test_native_loader_dispatch_without_weights(self):
        fake = Mock()
        fake.AutoConfig.from_pretrained.return_value=SimpleNamespace(vision_config=object())
        prop = SimpleNamespace(total_memory=128*2**30)
        for probe in (False,True):
            with patch.dict(sys.modules,transformers=fake),patch.object(editors,"require_host"),patch.object(
                    torch.cuda,"get_device_properties",return_value=prop),patch.object(torch.cuda,"set_per_process_memory_fraction",side_effect=AssertionError):
                editor = editors.load_qwen4_global_editor(probing=probe)
            self.assertEqual(editor.backend,"native_bf16")
            args,kw = fake.AutoModelForImageTextToText.from_pretrained.call_args
            self.assertEqual(args,("Qwen/Qwen4-35B-A3B",))
            self.assertEqual(kw,dict(dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation="eager" if probe else "sdpa"))
        with patch.dict(os.environ,PAPER8_DGX_SPARK="0"):
            self.assertEqual(editors.resolve_backend("auto",40*2**30),"unsloth")

    def test_archive_bytes_and_preflight_digests(self):
        manifest = json.loads(preflight.MANIFEST.read_bytes())
        payload, rebuilt = stage.build(ext.REFERENCE)
        self.assertEqual(manifest,rebuilt)
        self.assertEqual(payload,stage.ARCHIVE.read_bytes())
        self.assertEqual(hashlib.sha256(payload).hexdigest(),manifest["archive_sha256"])
        preflight.verify_files(manifest)
        with tarfile.open(fileobj=io.BytesIO(payload),mode="r:gz") as archive:
            for member in archive:
                self.assertNotIn("/data/",member.name)
                contents = archive.extractfile(member).read()
                if member.name.endswith(".gz"):
                    contents = gzip.decompress(contents)
                self.assertIsNone(stage.BANNED.search(contents),member.name)
        self.assertIsNone(stage.BANNED.search(preflight.MANIFEST.read_bytes()))
        self.assertNotIn(b"\r",(HERE/"run_dgx_spark_pipeline.sh").read_bytes())


if __name__=="__main__":
    unittest.main()
