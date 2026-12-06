"""Scientific editing with a hard conservation fuse and two structural rewards."""
from time import perf_counter

from .features_fast import extract_features
from .gate0_invariants import check_invariants
from .gate1_cadence import cadence, profiles
from .gate2_discourse_dag import discourse
from .nli_gate import EntailmentGate


class SciEditEnv:
    def __init__(self, enable_nli_gate=False, nli_scorer=None, tau_entail=.85, tau_contra=.1):
        self.nli = EntailmentGate(nli_scorer,tau_entail,tau_contra) if enable_nli_gate else None

    def score_passage(self, source_text=None, candidate_text=None, discipline=None, *, invariants=None):
        ref = profiles()[discipline]
        reasons, sentences = check_invariants(source_text, candidate_text, invariants, self.nli)
        if reasons:
            return dict(reward=-1., gate0_pass=False, failure_reasons=reasons)
        passage = extract_features(candidate_text, ref["center"][5], sentences)
        source = None
        source_distance = None
        if source_text is not None:
            source = passage if source_text == candidate_text else extract_features(source_text, ref["center"][5])
            if source is not passage:
                source_distance = cadence(source.vector, discipline)[0]
        distance, corridor = cadence(passage.vector, discipline, source.vector if source else None,
                                     sum(n >= 4 for n in passage.lengths), source_distance=source_distance)
        if source is passage:
            source_distance = distance
        dag = discourse(passage, ref["corridors"]["nominalization_participle_rate"][1])
        raw = .40 + .085*corridor + dag["reward"]
        reward = min(1., raw) if raw >= 0 else -.95 * (-raw) / (.95 - raw)
        return dict(reward=reward, gate0_pass=True, failure_reasons=[], features=passage.vector,
                    source_distance=source_distance,
                    delta_distance=distance-source_distance if source else None,
                    delta_iqr=passage.vector[1]-source.vector[1] if source else None,
                    buzz_count=passage.buzz_count, distance=distance, tau_d=ref["tau_d"], cadence_reward=corridor, discourse=dag)

    def score_batch(self, sources, candidates, disciplines):
        return [self.score_passage(x,y,d) for x,y,d in zip(sources,candidates,disciplines,strict=True)]

    def benchmark_cpu_throughput(self, sources, candidates, disciplines):
        if self.nli is not None:
            raise ValueError("The CPU benchmark requires deterministic gates")
        start = perf_counter()
        scores = self.score_batch(sources, candidates, disciplines)
        elapsed = perf_counter()-start
        return dict(passages=len(scores), seconds=elapsed, passages_per_sec=len(scores)/elapsed,
                    passed=sum(result["gate0_pass"] for result in scores))
