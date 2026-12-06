"""Three controlled rewards with the grouped completion interface."""
import json
import math
from pathlib import Path

import numpy as np

from .features_fast import extract_features
from .sciedit_env import SciEditEnv


def completion_text(item):
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item and item[-1].get("role") == "assistant":
        return item[-1]["content"]
    raise ValueError("Expected text or a conversation ending with an assistant turn")


def proxy_features(text):
    f = extract_features(text)
    n = max(len(f.words),1)
    return (f.vector[0], f.vector[1], f.vector[3], f.vector[4],
            len(f.words)/max(1,len(f.lengths)), 100*f.buzz_count/n, f.nominal_rate)


class Arm1BlackBoxDetectorReward:
    __name__ = "training_journal_proxy"

    def __init__(self, parameters=None):
        if parameters is None:
            parameters = json.loads(Path(__file__).with_name("proxy_fixture.json").read_text(encoding="utf8"))
        self.parameters = parameters
        self.weights = np.array(parameters["weights"])

    @classmethod
    def fit(cls, training_pairs, training_journals):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        rows, labels, journals = [], [], set()
        allowed = set(training_journals)
        for pair in training_pairs:
            journal = pair["journal_code"]
            if pair["split"] != "train" or journal not in allowed:
                raise ValueError("Proxy fit requires training-journal pairs")
            journals.add(journal)
            rows.extend([proxy_features(pair["gold_text"]), proxy_features(pair["draft_text"])])
            labels.extend([0,1])
        scaler = StandardScaler().fit(rows)
        model = LogisticRegression(max_iter=500, random_state=8).fit(scaler.transform(rows),labels)
        weights = model.coef_[0]/scaler.scale_
        return cls(dict(weights=weights.tolist(), bias=float(model.intercept_[0]-weights @ scaler.mean_),
                        train_journals=sorted(journals), pairs=len(rows)//2))

    def __call__(self, prompts, completions, **kwargs):
        scores = []
        for item in completions:
            logit = float(np.dot(self.weights,proxy_features(completion_text(item)))+self.parameters["bias"])
            scores.append(-math.tanh(logit/2))
        return scores


class Arm2MonotoneShortDelexReward:
    __name__ = "short_sentence_delex"

    def __call__(self, prompts, completions, **kwargs):
        scores = []
        for item in completions:
            f = extract_features(completion_text(item))
            mean = sum(f.lengths)/len(f.lengths) if f.lengths else math.inf
            scores.append(.9*f.vector[0] + .8*math.exp(-mean/16) + .3*int(f.buzz_count == 0) - 1.)
        return scores


class Arm3SciEditRLVRReward:
    __name__ = "structural_rlvr"

    def __init__(self, **options):
        self.env = SciEditEnv(**options)

    def __call__(self, prompts, completions, **kwargs):
        texts = [completion_text(c) for c in completions]
        results = self.env.score_batch(kwargs["source_text"], texts, kwargs["discipline"])
        return [r["reward"] for r in results]
