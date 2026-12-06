"""Exact multisets for quantities, bound units, statistical relations and citations."""
from collections import Counter
from decimal import Decimal
import re

from .features_fast import sentence_parts
from .lexicon import WORD

NUM = r"[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+−-]?\d+)?"
QUANTITY = re.compile(rf"({NUM})(?:\s*([%‰]))?")
HAS_DIGIT = re.compile(r"\d")
CI_LABEL = re.compile(r"\b(?:CI|confidence\s+interval)\b", re.I)
YEAR_END = re.compile(r"\d{4}[a-z]?\s*$", re.I)
CI = re.compile(rf"(?:(?P<level>{NUM})\s*%\s*)?(?P<label>CI|confidence\s+interval)\s*[:,=]?\s*"
                rf"[\[(]?\s*(?P<lo>{NUM})\s*(?:,|–|—|-|\bto\b)\s*(?P<hi>{NUM})\s*[\])]?", re.I)
PAIR = re.compile(rf"\(\s*({NUM})\s*(?:–|—|-|\bto\b)\s*({NUM})\s*\)", re.I)
P_VALUE = re.compile(rf"\bp\s*(<=|>=|≤|≥|=|<|>)\s*({NUM})", re.I)
PLUS_MINUS = re.compile(rf"({NUM})\s*±\s*({NUM})")
LABEL = r"\d+(?:\s*[-–]\s*\d+)?"
BRACKET_CITE = re.compile(rf"\[\s*({LABEL}(?:\s*[,;]\s*{LABEL})*)\s*\]")
PARENS = re.compile(r"\(([^()]*)\)")
# Keep the complete attributed author string, including a named coauthor.
AUTHOR_YEAR = re.compile(r"([^\W\d_](?:[^\W\d_]|[’'., &-])*?)\s*,?\s*((?:1[5-9]|20)\d{2}[a-z]?)", re.I)
UNITS = ("mg g kg μg ug ng mL ml L μL uL km m cm mm μm um nm °C K Hz kHz MHz GHz Pa "
         "kPa MPa GPa mol mmol μmol umol M mM μM uM nM ha yr ka Ma dB W kW MW V mV "
         "eV keV s ms min h d ppm ppb psu").split()
ATOM = "(?:" + "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True)) + ")"
POWER = r"(?:\^?[−-]\d+|[⁻⁺]?[¹²³⁴⁵⁶⁷⁸⁹⁰]+|\^\d+)?"
UNIT = re.compile(rf"\s*({ATOM}{POWER}(?:(?:\s*[/·⋅]\s*{ATOM}{POWER})|(?:\s+{ATOM}(?:[−-]\d+|[⁻⁺][¹²³⁴⁵⁶⁷⁸⁹⁰]+)))*)"
                  r"(?![^\W\d_])")
WRAPPER = re.compile(r"(?:\bhere\s+is\s+the\s+revised\b|\[(?:system|user|assistant)\]|" + chr(96)*3 + ")", re.I)
BRACES = re.compile(r"[][()]")
OP = {"≤": "<=", "≥": ">="}


def value(raw):
    return Decimal(raw.replace(",", "").replace("−", "-"))


def canonical_unit(raw):
    raw = raw.replace("µ", "μ")
    raw = re.sub(r"(?<![A-Za-z])u(?=mol|[gLmM])", "μ", raw)
    return re.sub(r"\s*([/·⋅])\s*", r"\1", raw).replace("ml", "mL").replace("−", "-")


def extract_invariants(text):
    stats, numeric_citations, authors = Counter(), Counter(), Counter()
    text = text.replace("µ", "μ")
    numbers, units = Counter(), Counter()
    word_count = len(WORD.findall(text))
    if not HAS_DIGIT.search(text):
        return dict(numbers=numbers, units=units, statistics=stats,
                    citations=({}, authors), word_count=word_count)

    def interval(m):
        level = m["level"]
        stats[("ci", value(level) if level else None, value(m["lo"]), value(m["hi"]))] += 1
        if level:
            numbers[(value(level), "%")] += 1
        numbers[(value(m["lo"]), None)] += 1
        numbers[(value(m["hi"]), None)] += 1
        return " "

    masked = CI.sub(interval, text) if CI_LABEL.search(text) else text
    def unlabelled_range(m):
        a, b = value(m[1]), value(m[2])
        stats[("range", a, b)] += 1
        numbers[(a, None)] += 1
        numbers[(b, None)] += 1
        return " "
    if "(" in masked:
        masked = PAIR.sub(unlabelled_range, masked)

    def labels(m):
        for part in re.split("[,;]", m[1]):
            span = re.split("[-–]", part)
            a, b = int(span[0]), int(span[-1])
            if b < a:
                authors[("descending_range", part.strip())] += 1
            else:
                # Difference counts encode even very long ranges without expansion.
                numeric_citations[a] += 1
                numeric_citations[b+1] -= 1
        return " "

    masked = BRACKET_CITE.sub(labels, masked)

    def author_group(m):
        entries = [AUTHOR_YEAR.fullmatch(part.strip()) for part in m[1].split(";")]
        if not all(entries):
            return m[0]
        for entry in entries:
            label = re.sub(r"\s+", " ", entry[1].lower().replace(".", "").strip(" ,"))
            label = re.sub(r"\s+(?:and|&)\s+", " & ", label)
            authors[(label, entry[2].lower())] += 1
        return " "

    # Avoid running the author grammar on long parenthetical prose without a year.
    masked = PARENS.sub(lambda m: author_group(m) if YEAR_END.search(m[1]) else m[0], masked)
    for m in QUANTITY.finditer(masked):
        n = value(m[1])
        numbers[(n, m[2])] += 1
        unit = UNIT.match(masked, m.end())
        if unit:
            units[(n, canonical_unit(unit[1]))] += 1
    for op, number in P_VALUE.findall(masked):
        stats[("p", OP.get(op, op), value(number))] += 1
    if "±" in masked:
        for first, second in PLUS_MINUS.findall(masked):
            stats[("plus_minus", value(first), value(second))] += 1
    return dict(numbers=numbers, units=units, statistics=stats,
                citations=(dict((k,v) for k,v in numeric_citations.items() if v), authors),
                word_count=word_count)


def balanced(text):
    stack = []
    for bracket in BRACES.findall(text):
        if bracket in "([":
            stack.append(bracket)
        elif not stack or stack.pop() != {")": "(", "]": "["}[bracket]:
            return False
    return not stack


def check_invariants(source_text, candidate_text, invariants=None, nli=None):
    if isinstance(source_text, dict):
        invariants, source_text = source_text, None
    if invariants is None and not isinstance(source_text, str):
        raise ValueError("Supply source_text or pre-extracted invariants")
    actual = extract_invariants(candidate_text)
    expected = invariants if invariants is not None else (
        actual if source_text == candidate_text else extract_invariants(source_text))
    reasons = [key for key in ("numbers", "units", "statistics", "citations") if actual[key] != expected[key]]
    if not .75 <= actual["word_count"]/max(1, expected["word_count"]) <= 1.25:
        reasons.append("word_ratio")
    if not balanced(candidate_text):
        reasons.append("brackets")
    if WRAPPER.search(candidate_text):
        reasons.append("wrapper")
    parts = list(sentence_parts(candidate_text))
    tokens = [WORD.findall(s.lower()) for s in parts]
    sentences = [s for s,row in zip(parts,tokens) if len(row) >= 4]
    if len(sentences) < 3:
        reasons.append("sentence_count")
    normalized = [" ".join(row) for row in tokens]
    if len(normalized) != len(set(normalized)):
        reasons.append("duplicate_sentence")
    words = [w for row in tokens for w in row]
    total = len(words)-3
    if total > 0 and len(set(zip(words, words[1:], words[2:], words[3:])))/total < .76:
        reasons.append("fourgram_repetition")
    if nli is not None and not reasons:
        if source_text is None:
            raise ValueError("Bidirectional entailment requires the original source text")
        if not nli.passes(source_text, candidate_text):
            reasons.append("entailment")
    return reasons, [s for s,row in zip(parts,tokens) if row]
