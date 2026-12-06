"""Post-training CPU inference with the frozen Paper 7 v2.2 router and sentence boundary localizer."""
import argparse
import gzip
import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import torch
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
REFERENCE = Path(os.environ.get("PAPER7_REFERENCE",Path(__file__).resolve().parents[2]/"paper7_scientific_prose_rhythm"))/"engineering_suite"


class FrozenEvaluator:
    def __init__(self, reference=REFERENCE, v22_dir=None):
        reference = Path(reference)
        directory = Path(v22_dir or os.environ.get("PAPER7_V22_DIR") or
                         reference.parent / "phase1_scaleup/10_v22_followup_experiments")
        if not (directory / "v22_router_and_cusum.py").is_file() and (reference / "v22_router_and_cusum.py").is_file():
            directory = reference
        spec = importlib.util.spec_from_file_location("frozen_v22_router", directory / "v22_router_and_cusum.py")
        self.v22 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.v22)
        self.params = self.v22.load_parameters(directory / "prose_shield_v22_router.json")
        sys.path.insert(0,str(reference))
        from prose_shield import model_runtime as runtime
        from prose_shield import rhythm_features
        if Path(runtime.__file__).resolve().parents[1] != reference.resolve():
            raise ValueError("Reference runtime path mismatch")
        self.rhythm = rhythm_features
        self.runtime = runtime
        self.torch = torch
        self.bundle = torch.load(reference/"prose_shield_v21_tcn_block_attn.pt",
                                 weights_only=True,map_location="cpu")
        self.wild = runtime._sequence_model(self.bundle["wild_seq_es"])
        self.uniform = runtime._sequence_model(self.bundle["uniform_deconf_seq"])
        self.matched = runtime._restore(getattr(runtime,"Prose" + "ShieldHardenedNet")(True),
                                        self.bundle["stack_3comp"]["matched_state_dict"])

    def features(self, text, discipline, role):
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]
        sentences = [s for paragraph in paragraphs for s in self.rhythm.split_sentences(paragraph)]
        if not sentences:
            raise ValueError("No eligible narrative sentences")
        if len(sentences) <= 24:
            # The full reference extractor eagerly interpolates even a four-sentence passage.
            n = len(sentences)
            seq = np.zeros((12, 160), dtype=np.float32)
            seq[:, :n] = self.rhythm.channels([self.rhythm.describe(s) for s in sentences], np.linspace(0, 1, n)).T
            return SimpleNamespace(seq=seq, mask=np.arange(160) < n)
        if role not in self.rhythm.NARRATIVE:
            role = "Introduction"
        if not text.strip():
            raise ValueError("Empty candidate")
        doc = dict(paper_id="candidate",doi="",pmcid="",source_api="rewrite",tier="",journal_code="",
                   era="",pub_year=0,pub_date="",discipline=discipline,abstract_paragraphs=paragraphs if role=="Abstract" else [],
                   sections=[] if role=="Abstract" else [dict(sec_idx=0,canonical_role=role,paragraphs=paragraphs)],
                   meta_counts=dict(n_main_tables=0,n_main_figs=0,n_si_elements=0,n_si_text_mentions=0))
        return self.runtime.extract(doc)

    def wild_inputs(self, f):
        return self.runtime.sequence_inputs(torch.from_numpy(f.seq[None]), torch.from_numpy(f.mask[None]),
                                            self.bundle["wild_seq_es"])

    @torch.no_grad()
    def routed_scores(self, f, inputs):
        r, router, stack = self.runtime, self.v22, self.bundle["stack_3comp"]
        n = int(f.mask.sum())
        wild = self.wild(*inputs).item()
        short = stack_logit = 0.
        uniform_prob = stack_prob = None
        if n < 72:
            prefix = f.seq[:, :n].tolist()
            short = r.scalar_logits(stack["scalar_forest"], [router.prefix_scalar_features(prefix, n)]).item()
        if n > 24:
            grid = torch.from_numpy(f.uniform[None])
            mask = torch.ones((1, grid.shape[-1]), dtype=torch.bool)
            deconf = grid.clone()
            deconf[:, 11] = 0
            uniform = self.uniform(*r.sequence_inputs(deconf, mask, self.bundle["uniform_deconf_seq"]))
            scalar = r.scalar_logits(stack["scalar_forest"], [[f.metrics[k] for k in r.SCALAR_FEATURES]])
            components = torch.stack((uniform.double(), self.matched(grid, mask).double(), scalar.double()), dim=1)
            beta = stack["coefficients"]
            logit = ((components - stack["mean"]) / stack["scale"]) @ beta[1:] + beta[0]
            stack_logit, stack_prob = logit.item(), logit.sigmoid().item()
            uniform_prob = uniform.sigmoid().item()
        prob = router.route_probability(n, wild, short, stack_logit, stack_prob, self.params)
        result = dict(v22_probability=prob, wild_probability=router.probability(wild),
                      uniform_probability=uniform_prob, stack_probability=stack_prob, n_sentences=n,
                      route_branch="short_discrete_le24" if n <= 24 else "blend_25_71" if n < 72 else "stack_ge72")
        for nominal in (1, 5):
            threshold = router.cutoff(n, self.params, nominal) if n >= 4 else None
            result[f"threshold_{nominal}pct"] = threshold
            result[f"flagged_{nominal}pct_fpr"] = prob > threshold if threshold is not None else None
        return result

    def score(self, text, discipline="CompAI", role="Introduction"):
        f = self.features(text, discipline, role)
        return self.routed_scores(f, self.wild_inputs(f))

    @torch.no_grad()
    def localize_cusum(self, text, discipline="CompAI", role="Introduction"):
        f = self.features(text, discipline, role)
        x, mask, weights = self.wild_inputs(f)
        n = int(mask.sum())
        h = self.wild.sentence_states(x, mask)
        states = h[0, :, :n].T.double()
        delta = self.wild.block_representations(h, weights).diff(dim=1).abs().sum(-1)[0].tolist()
        result = self.v22.localize(states.tolist(), delta)
        t = round(result["cusum"] * n)
        jump = states[:t].sum(0) - (t / n) * states.sum(0)
        return dict(**result, cusum_max_stat=jump.norm().item() * math.sqrt(n / (t * (n-t))),
                    n_sentences=n, delta_l1_15=delta)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rewrites",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--v22-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.resolve()==args.rewrites.resolve():
        raise ValueError("Choose a separate output file")
    evaluator = FrozenEvaluator(args.reference, args.v22_dir)
    opener = gzip.open if args.rewrites.suffix==".gz" else open
    with opener(args.rewrites,"rt",encoding="utf8") as source, NamedTemporaryFile(
         mode="w",encoding="utf8",dir=args.output.parent,delete=False) as target:
        tmp = Path(target.name)
        try:
            for line in source:
                row = json.loads(line)
                result = evaluator.score(row["rewrite"],row["discipline"],row["section_role"])
                target.write(json.dumps(dict(id=row["id"],arm=row["arm"],dataset=row["dataset"],**result),allow_nan=False)+"\n")
            target.close()
            tmp.replace(args.output)
        finally:
            target.close()
            tmp.unlink(missing_ok=True)


if __name__=="__main__":
    main()
