"""CPU contracts for manuscript provenance, observational probes, interventions and runtime release."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import contextlib
import copy
import errno
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import types
import unittest
import uuid
from unittest.mock import Mock, patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
import torch

import build_qwen4_notebook as build
import extension_common as common
from editor_runtime import ContextOverflow, Editor
import global_fullpaper_eval as full
import mech_interp_3layer_probing as mech
from fulltext import fixture_record, full_document, manuscript, slots
from probe_experiment import experiment, reference_density, representation_drift
from probe_fixtures import (GOLD, HOLLOW, MockTokenizer, Qwen4HybridMock, Qwen7BMock,
                            structured_probe_fixture)

torch.set_num_threads(1)


class MemoryPath:
    def __init__(self, name, storage):
        self.name = name
        self.storage = storage

    def __truediv__(self, name):
        return MemoryPath(self.name + "/" + name, self.storage)

    def read_bytes(self):
        return self.storage[self.name]

    def exists(self):
        return self.name in self.storage


@contextlib.contextmanager
def test_directory():
    parent = HERE / ("test-" + uuid.uuid4().hex)
    try:
        # On Windows the standard library can repeatedly retry a denied mkdir.
        parent.mkdir()
        try:
            temp = tempfile.TemporaryDirectory(dir=parent)
        except BaseException:
            parent.rmdir()
            raise
    except OSError as error:
        if not isinstance(error, PermissionError) and error.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
            raise
        store = {}
        with patch.object(common, "atomic_write", lambda path, data: store.__setitem__(path.name, data)):
            yield MemoryPath("results", store)
    else:
        try:
            with temp as directory:
                yield Path(directory)
        finally:
            parent.rmdir()


test_directory.__test__ = False


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Qwen4HybridMock()
        cls.tok = MockTokenizer()
        cls.a = mech.observe(cls.model, cls.tok, GOLD)
        cls.b = mech.observe(cls.model, cls.tok, HOLLOW)

    def test_layout_and_observed_router_distributions(self):
        c = mech.discover_hybrid_components(self.model)
        self.assertEqual(list(c.attention), list(range(3, 40, 4)))
        self.assertEqual(set(c.delta), set(range(40)) - set(c.attention))
        self.assertEqual(list(c.ple), [1])
        self.assertEqual(len(c.routers), 40)
        for obs in (self.a, self.b):
            idx = obs.layout["target"]
            ids = torch.tensor(obs.layout["ids"])[idx]
            # Compute the ratio independently from native embeddings.
            with torch.inference_mode():
                expected = c.ple[1](ids).norm(dim=-1) / c.embedding(ids).norm(dim=-1)
            np.testing.assert_allclose(obs.l1[1]["ple_norm_ratio"], expected.numpy(), rtol=1e-5)
            row = obs.l1[3]
            self.assertEqual(len(row["token_entropy"]), len(idx))
            self.assertEqual(len(row["topk_indices"][0]), 2)
            self.assertAlmostEqual(sum(row["mean_probabilities"]), 1., places=5)
            self.assertTrue(all(0 <= v <= np.log(4) + 1e-6 for v in row["token_entropy"]))
        flat = mech.probe_l1_ple_moe_routing(torch.zeros(4, 4), 4)
        self.assertAlmostEqual(flat["utilization_gini"], 0.)
        self.assertAlmostEqual(flat["mean_entropy"], np.log(4), places=5)
        one = mech.probe_l1_ple_moe_routing(torch.tensor([[90., 0., 0., 0.]]), 1)
        self.assertAlmostEqual(one["utilization_gini"], .75)
        self.assertGreater(mech.js_divergence(self.a.l1[1]["mean_probabilities"], self.b.l1[1]["mean_probabilities"]), 0.)
        for prompt in ("standard", "lexical_ban", "structural"):
            obs = mech.observe(self.model, self.tok, GOLD, prompt)
            if prompt != "standard":
                self.assertGreater(mech.js_divergence(self.a.l1[0]["mean_probabilities"], obs.l1[0]["mean_probabilities"]), 0.)

    def test_recurrent_decay_and_grouped_targets(self):
        for i, row in self.a.l2.items():
            self.assertTrue(np.all((np.array(row["gamma"]) > 0) & (np.array(row["gamma"]) < 1)))
            self.assertGreater(row["temporal_variance"], 0.)
            self.assertGreater(np.mean(row["boundary_reset"]), 0.)
            self.assertEqual(len(row["boundary_reset"]), 3)
        cv = structured_probe_fixture()
        self.assertGreater(min(cv["r2"]), .7)
        held = sum(cv["held_out_groups"], [])
        self.assertEqual(len(held), len(set(held)))
        self.assertEqual(len(held), 12)
        with self.assertRaises(ValueError):
            mech.grouped_ridge([[1], [2]], [2, 4], ["same", "same"])

    def test_terminal_attention_and_indexer(self):
        for i in self.a.l3:
            human, hollow = self.a.l3[i], self.b.l3[i]
            self.assertGreater(human["entity_lookback_ratio"], hollow["entity_lookback_ratio"])
            self.assertGreater(hollow["generic_mass"], human["generic_mass"])
            self.assertEqual(len(human["indexer_terminal_block_scores"]), len(self.a.layout["sentences"][-1]))
            self.assertTrue(human["terminal_selected_indices"])
        self.assertFalse(set(self.a.layout["roots"]) & set(self.a.layout["body"]))
        self.assertFalse(set(self.b.layout["generic"]) & set(self.b.layout["roots"] + self.b.layout["body"]))

    def test_causal_monotonicity_and_cleanup(self):
        controller = mech.ActivationSteeringController(self.a.pooled[39][-1:], self.b.pooled[39][-1:])
        model = self.model
        ids = torch.tensor([self.a.layout["ids"]])
        last = model.layers[-1]
        hidden, logits = [], []
        direction = controller.direction
        token = (model.head.weight.detach() @ direction).argmax().item()
        def read(module, args, output):
            assert not torch.is_grad_enabled()
            hidden.append(float(output[0, -1] @ direction))
        with torch.inference_mode():
            baseline = model(ids).logits.clone()
            for alpha in mech.ALPHAS:
                with controller.apply(last, alpha):
                    handle = last.register_forward_hook(read)
                    try:
                        output = model(ids).logits
                    finally:
                        handle.remove()
                    logits.append(float(output[0, -1, token]))
                    torch.testing.assert_close(output[:, :-1], baseline[:, :-1])
                    model.generate(ids)
            torch.testing.assert_close(model(ids).logits, baseline)
        self.assertTrue(np.all(np.diff(hidden) > 0))
        self.assertTrue(np.all(np.diff(logits) > 0))
        self.assertEqual(controller.calls, 8)
        with self.assertRaises(KeyboardInterrupt), torch.inference_mode(), controller.apply(last, 1):
            raise KeyboardInterrupt()
        self.assertFalse(last._forward_hooks)

    def test_dense_comparison(self):
        results = {name: mech.observe(Qwen7BMock(name), self.tok, HOLLOW) for name in ("Base", "Arm1", "Arm3")}
        base = results["Base"]
        self.assertFalse(base.l2)
        self.assertTrue(0 <= base.l1[0]["cliche_gate_sparsity"] <= 1)
        self.assertGreater(base.l1[0]["plain_projection_entropy"], 0.)
        self.assertEqual(representation_drift(base.pooled, base.pooled)[5]["rms_difference"], 0.)
        shifts = [representation_drift(base.pooled, results[k].pooled)[5]["rms_difference"] for k in ("Arm1", "Arm3")]
        self.assertGreater(min(shifts), 0.)
        self.assertNotEqual(*shifts)

    def test_experiment_uses_disjoint_papers_and_generated_endings(self):
        sys.path.insert(0, str(common.DEFAULT_SUITE))
        from prose_shield import rhythm_features
        def sample(i):
            return dict(paper_id=str(i), pair_id=str(i), human_text=GOLD, llm_text=HOLLOW,
                        discipline="EarthHydro", human_ending="convergent", llm_ending="hollow")
        fit, held = [sample(0)], [sample(1), sample(2)]
        ref = reference_density(dict(abstract_paragraphs=[GOLD, HOLLOW], sections=[]), rhythm_features)
        report, states = experiment(Qwen7BMock(), self.tok, fit, held, {"1": ref, "2": ref}, rhythm_features)
        self.assertEqual(report["contrast_papers"], ["0"])
        self.assertEqual(len(report["observations"]), 12)
        self.assertEqual(set(report["ridge_by_prompt"]), set(mech.PROMPTS))
        self.assertEqual(states["0"].shape, (4, 8))
        for item in report["interventions"]:
            self.assertEqual([v["alpha"] for v in item["sweep"]], list(mech.ALPHAS))
            self.assertTrue(all(v["terminal"] and "dag_sink_in" in v for v in item["sweep"]))


class ManuscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = fixture_record(common.ROOT / "data")
        cls.doc = full_document(cls.record)

    def test_verified_complete_original_and_evaluation(self):
        from fulltext import from_xml
        with self.assertRaisesRegex(ValueError, "digest"):
            from_xml(self.record, b"damaged")
        source = self.doc
        self.assertEqual(source["fulltext_source"], "verified_jats")
        self.assertEqual(source["paper_id"], "reservoir-fixture")
        self.assertEqual(len(source["sections"]), 4)
        self.assertGreater(len(list(slots(source))), len(self.record["passages"]))
        self.assertEqual(len(list(slots(source))), 6)
        edited, trace = full.rewrite_full_paper_globally(source, full.MockEditor())
        self.assertTrue(all(t["attempts"] in (2, 3) for t in trace))
        self.assertTrue(all("numbers" in t["rejected"][0] for t in trace))
        for (_, a, i), (_, b, j) in zip(slots(source), slots(edited), strict=True):
            self.assertEqual(full.jats.invariants(a[i]), full.jats.invariants(b[j]))
        with patch.object(torch, "load", wraps=torch.load) as loader:
            evaluator = full.FrozenEvaluator()
            pair = full.evaluate_full_paper_pair(source, edited, evaluator)
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(loader.call_args.kwargs, {"weights_only": True, "map_location": "cpu"})
        for arm in pair.values():
            self.assertEqual(arm["paper_mean"]["anchor_conservation_rate"], 1.)
            self.assertIn("mahalanobis_distance", arm["paper_mean"])
            macro = arm["macro"]
            for key in ("inter_block_continuity", "full_order_inter_block_continuity"):
                d = macro[key]
                self.assertEqual(len(d["cosine_adj_15"]), 15)
                self.assertEqual(len(d["delta_l1_15"]), 15)
                self.assertEqual(d["min_cosine_transition_block"], int(np.argmin(d["cosine_adj_15"])) + 1)
                self.assertAlmostEqual(d["mean_delta_l1_15"], np.mean(d["delta_l1_15"]))
            self.assertGreater(macro["wild_sentences"], 0)
            self.assertEqual(macro["full_order_sentences"], macro["wild_sentences"])
            self.assertTrue(all(0 <= macro[k] <= 1 for k in
                            ("dual_scale_wild_prob", "dual_scale_deconf_seq_prob", "dual_scale_stack_prob")))

    def test_context_and_retry_on_all_anchor_types(self):
        p = "Sediment traps retained 20 mg of clay [4]. Clay loss was low (p < 0.05). The sediment interval was 95% CI [2, 8]."
        q = "Clay traps retained mineral grains. Rainfall moved grains downstream. The traps retained sediment."
        doc = dict(title="Floodplain sediments", discipline="EarthHydro", abstract_paragraphs=[p],
                   sections=[dict(raw_title="Results", paragraphs=[q])])
        calls = []
        def editor(prefix, request, source, attempt):
            calls.append((prefix, request, source))
            if source == p:
                return (p.replace("20 mg", "21 g").replace("[4]", "[5]").replace("p <", "p >").replace("2, 8", "2, 9")
                        if attempt == 1 else p.replace("retained", "captured"))
            return q
        edited, trace = full.rewrite_full_paper_globally(doc, editor)
        self.assertTrue({"numbers", "units", "statistics", "citations"} <= set(trace[0]["rejected"][0]))
        self.assertIn("Floodplain sediments", calls[0][0])
        self.assertIn(q, calls[0][0])
        self.assertIn(edited["abstract_paragraphs"][0], calls[-1][1])
        calls.clear()
        full.rewrite_full_paper_globally(doc, editor, "isolated_paragraph")
        self.assertTrue(all(not prefix for prefix, _, _ in calls))
        self.assertNotIn(q, calls[0][1])
        self.assertNotIn(p, calls[-1][1])
        original, trace = full.rewrite_full_paper_globally(doc, lambda *args: "Broken 9999.")
        self.assertEqual(doc, original)
        self.assertTrue(all(t["fallback"] and t["attempts"] == 3 for t in trace))
        swap_src = "Sediment traps retained 20 mg of clay [4]. Rainfall moved mineral grains downstream [5]. Clay loss was low (p < 0.05). Traps captured fine silt. Silt settled rapidly."
        swap_cand = "Sediment traps retained 20 mg of clay [5]. Rainfall moved mineral grains downstream [4]. Clay loss was low (p < 0.05). Traps captured fine silt. Silt settled rapidly."
        swap_res = full.score(common.verifier.SciEditEnv(), swap_src, swap_cand, "EarthHydro")
        self.assertFalse(swap_res["gate0_pass"])
        self.assertIn("exact_citations_bracket", swap_res["failure_reasons"])

    def test_checkpoints_and_read_only_fallback(self):
        for simulated in (False, True):
            context = patch.object(tempfile, "TemporaryDirectory", side_effect=PermissionError()) if simulated else contextlib.nullcontext()
            with context, test_directory() as root:
                identity = dict(paper_id="same/id", mode="global")
                path = common.result_path(root, identity)
                self.assertIsNone(common.saved_result(path, identity))
                common.commit_result(path, identity, paper="complete text")
                self.assertEqual(common.saved_result(path, identity)["paper"], "complete text")
                with self.assertRaises(ValueError):
                    common.saved_result(path, dict(identity, mode="isolated_paragraph"))
                if isinstance(root, Path):
                    with patch.object(os, "replace", side_effect=OSError()), self.assertRaises(OSError):
                        common.commit_result(path, identity, paper="partial")
                    self.assertEqual(len(list(root.iterdir())), 1)
                    self.assertEqual(common.saved_result(path, identity)["paper"], "complete text")

    def test_generation_reuses_only_the_shared_token_prefix(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **options):
                return "<u>" + messages[0]["content"] + "<a>"

            def encode(self, text, **options):
                return list(text.encode("ascii"))

            def decode(self, tokens, **options):
                return bytes(tokens.tolist()).decode("ascii")

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(128, 2)
                self.prefills = []
                self.histories = []

            def get_input_embeddings(self):
                return self.emb

            def forward(self, input_ids, attention_mask, past_key_values=None, **options):
                assert not torch.is_grad_enabled()
                history = past_key_values if past_key_values is not None else []
                self.prefills.append(input_ids.shape[1])
                history.extend(input_ids[0].tolist())
                assert len(history) == attention_mask.shape[1]
                return types.SimpleNamespace(cache=history)

            def generate(self, input_ids, past_key_values, **options):
                assert not torch.is_grad_enabled()
                self.histories.append(past_key_values.copy())
                assert input_ids[0, :len(past_key_values)].tolist() == past_key_values
                past_key_values.append(127)
                return torch.cat((input_ids, torch.tensor([[65]])), 1)

        model = Decoder()
        editor = Editor(Tokenizer(), model)
        prefix = "p" * 1500
        self.assertEqual(editor(prefix, "edit 1", "sample", 1), "A")
        calls = len(model.prefills)
        self.assertEqual(editor(prefix, "edit 2", "sample", 1), "A")
        self.assertEqual(len(model.prefills), calls)
        self.assertEqual(model.histories[0], model.histories[1])
        editor(prefix, "revised" * 200, "sample", 1)
        self.assertLessEqual(max(model.prefills), 512)
        self.assertGreater(len(model.histories[-1]), len(model.histories[0]))
        with self.assertRaises(ContextOverflow):
            editor(prefix, "x" * 32000, "sample", 1)


class PackagingTests(unittest.TestCase):
    def test_schema_and_deterministic_archive(self):
        import nbformat
        bundle = build.bundle_bytes()
        self.assertEqual(bundle, build.bundle_bytes())
        self.assertEqual(bundle, (HERE / build.BUNDLE).read_bytes())
        notebook = build.notebook_bytes(bundle)
        self.assertEqual(notebook, (HERE / build.NOTEBOOK).read_bytes())
        book = nbformat.reads(notebook.decode(), as_version=4)
        nbformat.validate(book)
        self.assertEqual(len(book.cells), 4)
        self.assertTrue(all(cell.cell_type == "code" for cell in book.cells))
        for cell in book.cells:
            compile(cell.source, cell.id, "exec")
        self.assertIn(common.sha(bundle), book.cells[1].source)
        with ZipFile(io.BytesIO(bundle)) as z:
            self.assertIn("sciedit_env/calibration_profiles.json", z.namelist())
            self.assertFalse(any(n.endswith((".pt", ".safetensors")) for n in z.namelist()))
            self.assertIsNone(z.testzip())

    def test_hardware_fuse_executes(self):
        for gpu, major, vram, ram, ok in (("T4", 7, 16, 80, False), ("L4", 8, 24, 80, False),
                ("A100", 8, 40, 47.99, False), ("A100", 8, 37, 80, False), ("A100", 7, 80, 80, False),
                ("CPU", 0, 0, 80, False), ("A100-SXM4-40GB", 8, 40, 80, True), ("A100", 8, 80, 80, True)):
            with self.subTest(gpu=gpu, ram=ram, major=major):
                runtime = Mock()
                module = types.ModuleType("google.colab")
                module.runtime = runtime
                with patch.dict(sys.modules, {"google.colab": module}), patch.object(os, "sysconf", create=True,
                        side_effect=lambda key: 4096 if key == "SC_PAGE_SIZE" else ram * 2**30 / 4096), \
                        patch.object(torch.cuda, "is_available", return_value=gpu != "CPU"), \
                        patch.object(torch.cuda, "get_device_capability", return_value=(major, 0)), \
                        patch.object(torch.cuda, "get_device_name", return_value=gpu), \
                        patch.object(torch.cuda, "get_device_properties", return_value=types.SimpleNamespace(total_memory=vram*2**30)), \
                        contextlib.redirect_stdout(io.StringIO()):
                    if ok:
                        exec(build.HARDWARE, {})
                        runtime.unassign.assert_not_called()
                    else:
                        with self.assertRaises(RuntimeError):
                            exec(build.HARDWARE, {})
                        runtime.unassign.assert_called_once()

    def test_exit_fuse_success_exception_and_corrupt_receipt(self):
        for error in (None, KeyboardInterrupt(), ValueError("missing file"), "corrupt"):
            rt, crash = Mock(), Mock()
            receipt = dict(status="complete", bundle_sha256="test", manifests={})
            space = dict(runtime=rt, record_crash=crash, RECEIPT=Mock(read_bytes=lambda: common.encoded(receipt)),
                        SHA256="test", json=json, run_experiments=Mock(return_value=receipt))
            if error == "corrupt":
                space["SHA256"] = "different"
            elif error is not None:
                space["run_experiments"].side_effect = error
            with contextlib.redirect_stdout(io.StringIO()):
                if error is None:
                    exec(build.RELEASE, space)
                    crash.assert_not_called()
                else:
                    with self.assertRaises(BaseException):
                        exec(build.RELEASE, space)
                    crash.assert_called_once()
            rt.unassign.assert_called_once()
        self.assertIn("time.sleep(90)", build.SETUP)
        self.assertIn("crash_report.log", build.SETUP)

    def test_no_internal_names(self):
        sys.path.insert(0, str(common.ROOT / "scripts"))
        from release_policy import BANNED as pattern
        def inspect(name, payload):
            self.assertIsNone(pattern.search(name.encode()), name)
            if name.endswith(".gz"):
                payload = gzip.decompress(payload)
            if name.endswith(".zip"):
                with ZipFile(io.BytesIO(payload)) as z:
                    for item in z.namelist():
                        inspect(item, z.read(item))
            self.assertIsNone(pattern.search(payload), name)
        for path in HERE.rglob("*"):
            if path.is_file():
                inspect(path.relative_to(HERE).as_posix(), path.read_bytes())

    def test_all_frozen_stage_hashes(self):
        default_expected = {
            "SCIEDIT_ENV_VERIFICATION_RECEIPT.json": "691d153d9e034517cb32df1941121a04ec6b2b1818d2e656b274dd642c2fc29e",
            "data/CORPUS_3600_BUILD_RECEIPT.json": "4290a695504a94e6933c84502f077ee3841bac4c13a6528acf81c26e6379d4d7",
            "data/CORPUS_FULL12K_ELITE_BUILD_RECEIPT.json": "5666085f2666fc7ef38a40d66a9887a86788110b19c794c5c604682717ec35e8",
            "03_training_colab/paper8_cloud_bundle.zip": "e4c68bc1341e69310d5f37ba08e05fc705aa6b5f3c2fa4d7c631c47a152cc2ac",
            "03_training_colab/Launch_Paper8_SciEdit_RLVR_A100_L4.ipynb": "e70191e6029f6470288e85aac58c073c5b2b1ec0bc0b2c06ee67ec6e694fbc4e",
            "tests/cpu_verification.json": "e6745d462fd571fd09fac0393c81ebde4bb77c1cdde94f3cdee3cb921743b148",
        }
        path = os.environ.get("PAPER8_FROZEN_HASHES")
        expected = json.loads(Path(path).read_bytes()) if path else default_expected
        self.assertGreaterEqual(len(expected), 6)
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((common.ROOT / name).read_bytes()).hexdigest(), digest, name)


if __name__ == "__main__":
    unittest.main()

