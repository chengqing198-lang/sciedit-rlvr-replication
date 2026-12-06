"""Discipline-specific Mahalanobis distance and zero-gradient corridor."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def profiles():
    return json.loads(Path(__file__).with_name("calibration_profiles.json").read_text(encoding="utf8"))["domains"]


@lru_cache(maxsize=6)
def coordinates(discipline):
    ref = profiles()[discipline]
    return tuple(np.array(ref[k], dtype=float) for k in ("center", "scale", "precision"))


def cadence(vector, discipline, source_vector=None, n_valid=None, *, source_distance=None):
    center, scale, precision = coordinates(discipline)
    z = (np.asarray(vector) - center) / scale
    z[5] = 0.
    distance = float(np.sqrt(z @ precision @ z))
    tau = profiles()[discipline]["tau_d"]
    reward = min(0., tau-distance)
    if source_vector is None:
        return distance, reward
    short_share, iqr = vector[:2]
    delta_iqr = iqr - source_vector[1]
    p25 = profiles()[discipline]["corridors"]["sent_len_iqr"][0]
    floor = min(6.5, .5 * p25)
    reward -= 6. * max(0., short_share - .72) / .28
    if (n_valid or 0) >= 5 and (short_share > .55 or delta_iqr < -.5):
        reward -= 1.35 * max(0., floor - iqr)
    if iqr < p25:
        reward -= 1.50 * max(0., -delta_iqr - 1.)
    if source_vector is not vector:
        if source_distance is None:
            source_distance = cadence(source_vector, discipline)[0]
        delta = distance - source_distance
        reward += min(2.4, .85 * max(0., -delta))
        if distance > tau:
            reward -= min(6., .90 * max(0., delta))
    return distance, reward
