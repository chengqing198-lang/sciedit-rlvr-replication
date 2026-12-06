"""Standalone passage features in the six document-profile coordinates."""
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np

from .lexicon import (BUZZ, CLOSED, END, ES_NOUNS, NOMINAL, NUMBER, PARTICIPLE,
                      PROTECTED, STOP, TOKEN, VERBS, WORD)

FEATURES = ("short_sent_le16_share", "sent_len_iqr", "intro_funnel_slope",
            "mean_max_noun_chain", "local_alternation_index", "main_tables_count")
BUZZ_SET = frozenset(BUZZ)
CLAUSE = re.compile("[,;—–]")
BRACKETS = re.compile("[()]")
HAS_LETTER = re.compile(r"[^\W\d_]")
GENERIC = frozenset("""framework paradigm landscape architecture study findings results analysis
approach method model system process dynamics implications insights interplay nexus context
perspective aspect frameworks paradigms landscapes architectures studies finding result
analyses approaches methods models systems processes implication insight contexts perspectives
aspects overall collectively""".split())
NON_ENTITIES = CLOSED | STOP | VERBS | GENERIC | BUZZ_SET


def sentence_parts(text):
    shadow = PROTECTED.sub(lambda m: m[0].replace(".", "․"), text)
    start = 0
    for match in END.finditer(shadow):
        yield text[start:match.end()].strip()
        start = match.end()
    if text[start:].strip():
        yield text[start:].strip()


def split_sentences(text):
    return [s for s in sentence_parts(text) if len(WORD.findall(s)) >= 4]


@lru_cache(maxsize=32768)
def token_traits(token):
    alpha = bool(HAS_LETTER.search(token))
    noun = (alpha and token not in CLOSED and token not in VERBS and not token.endswith("ed")
            and (not token.endswith("es") or token in ES_NOUNS))
    return noun, len(token) >= 7 and bool(NOMINAL.search(token)), alpha and token not in NON_ENTITIES


def chain_length(tokens):
    longest = run = 0
    for token in tokens:
        run = run + 1 if token_traits(token)[0] else 0
        longest = max(longest, run)
    return longest


def max_noun_chain_len(text):
    return chain_length(TOKEN.findall(text.lower()))


@dataclass
class Passage:
    sentences: list
    words: list
    lengths: list
    chains: list
    entities: list
    nominal_rate: float
    buzz_count: int
    vector: tuple


def mattr(words, width=50):
    if not words:
        return 0.
    width = min(width, len(words))
    # Count the number of windows containing each occurrence for the first time.
    last = {}
    total = 0
    end = len(words) - width
    for i, word in enumerate(words):
        total += max(0, min(i, end) - max(0, i-width+1, last.get(word, -1)+1) + 1)
        last[word] = i
    return total / (width * (end + 1))


@lru_cache(maxsize=8192)
def sentence_features(s):
    tokens = TOKEN.findall(s)
    words = [t for t in tokens if t[0].isalnum()]
    lower = [t.lower() for t in words]
    n = len(words)
    if not n:
        return None
    chain = chain_length(t.lower() for t in tokens)
    nominal = sum(token_traits(t)[1] for t in lower) + len(PARTICIPLE.findall(s))
    depth = pairs = 0
    for bracket in BRACKETS.findall(s):
        if bracket == "(":
            depth += 1
        elif depth:
            pairs += 1
            depth -= 1
    density = (n/25, sum(map(len, words))/(7*n), chain/5, nominal/n,
                    20*len(CLAUSE.findall(s))/n, 20*(len(NUMBER.findall(s))+pairs)/n,
                    20*sum(t.isupper() and len(HAS_LETTER.findall(t)) >= 2 for t in words)/n)
    return (lower, chain, nominal, density, frozenset(w for w in lower if token_traits(w)[2]),
            sum(w in BUZZ_SET for w in lower))


def extract_features(text, table_center=0., sentences=None):
    parts = list(sentence_parts(text)) if sentences is None else sentences
    used = []
    lengths, chains, entities, all_words, density = [], [], [], [], []
    nominal_total = buzz_count = 0
    for s in parts:
        row = sentence_features(s)
        if row is None:
            continue
        lower, chain, nominal, channels, entity_set, buzz = row
        used.append(s)
        lengths.append(len(lower))
        chains.append(chain)
        density.append(channels)
        entities.append(set(entity_set))
        all_words.extend(lower)
        nominal_total += nominal
        buzz_count += buzz

    # The reference cadence sample excludes fragments; discourse includes them.
    valid = [i for i,w in enumerate(lengths) if w >= 4]
    sizes = [lengths[i] for i in valid]
    count = len(valid)
    slope = alternation = iqr = 0.
    if count >= 2:
        # Slope on [0,1] after within-passage standardization of seven density channels.
        matrix = np.asarray([density[i] for i in valid])
        std = matrix.std(axis=0)
        weights = np.arange(count, dtype=float) - (count-1)/2
        slopes = (weights @ matrix) * ((count-1)/(weights @ weights))
        slope = float(np.divide(slopes, std, out=np.zeros(7), where=std > 1e-12).mean())
        alternation = sum(abs(a-b)/(a+b) for a,b in zip(sizes, sizes[1:]))/(count-1)
        ordered = sorted(sizes)
        def quantile(q):
            i, frac = divmod(q*(count-1), 1)
            j = int(i)
            return ordered[j] + frac*(ordered[min(j+1,count-1)]-ordered[j])
        iqr = quantile(.75) - quantile(.25)
    vector = (sum(n <= 16 for n in sizes)/max(count,1), iqr, slope,
              sum(chains[i] for i in valid)/max(count,1), alternation, table_center)
    return Passage(used, all_words, lengths, chains, entities,
                   100*nominal_total/max(len(all_words),1), buzz_count, vector)
