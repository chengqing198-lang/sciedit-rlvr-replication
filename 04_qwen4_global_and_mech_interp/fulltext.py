"""Recover complete ordered manuscripts from structured records or verified JATS originals."""
import sys
sys.dont_write_bytecode = True
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gzip
import importlib
import itertools
import json
import re
from pathlib import Path
from urllib.request import urlopen

from lxml import etree
from extension_common import HERE, FIXTURE_SHA, atomic_write, sha

jats = importlib.import_module("01_corpus_builder.jats_passage_parser")
COUNTS = ("n_main_figs", "n_main_tables", "n_si_elements", "n_si_text_mentions")


def read_records(data, caches=("harvest_cache_3600", "harvest_cache_12k")):
    receipt = json.loads((data / "CORPUS_3600_BUILD_RECEIPT.json").read_bytes())
    manifest = data / "corpus_3600_paper_manifest.jsonl.gz"
    if not manifest.is_file():
        manifest = HERE / "fixtures/heldout_manifest.jsonl.gz"
    with gzip.open(manifest, "rt", encoding="utf8") as stream:
        index = {r["paper_id"]: r for r in map(json.loads, stream) if r["split"] == "test_unseen_journal"}
    seen = set()
    for cache in caches:
        if cache == "harvest_cache_3600" and not (data / cache).is_dir():
            for record in index.values():
                if record["journal_code"] in receipt["held_out_journals"] and 0 < record["pub_year"] < 2023:
                    seen.add(record["paper_id"])
                    yield record
            continue
        paths = [sorted((data / cache / journal).glob("*.json")) for journal in receipt["held_out_journals"]]
        for row in itertools.zip_longest(*paths):
            for journal, path in zip(receipt["held_out_journals"], row):
                if path is None:
                    continue
                record = json.loads(path.read_bytes())
                key = record["paper_id"]
                if (journal != record["journal_code"] or not 0 < int(record["pub_year"]) < 2023
                        or key in seen or (cache == "harvest_cache_3600" and key not in index)):
                    continue
                seen.add(key)
                yield record


def fixture_record(data=None):
    return dict(paper_id="reservoir-fixture", discipline="EarthHydro", xml_sha256=FIXTURE_SHA, passages=[])


def section_role(title, parent_role):
    for pattern, role in [(r"introduct|background", "Introduction"), (r"method|material|experiment", "Methods"),
                          (r"result|finding", "Results"), (r"discuss|limitation", "Discussion"),
                          (r"conclu|summary", "Conclusion")]:
        if re.search(pattern, title, re.I):
            return role
    return parent_role


def from_xml(record, payload):
    if sha(payload) != record["xml_sha256"]:
        raise ValueError(f"Original XML digest mismatch for {record['paper_id']}")
    root = etree.fromstring(payload, parser=etree.XMLParser(resolve_entities=False, no_network=True))
    article = root if root.tag == "article" else root.find(".//article")
    if article is None or article.find("body") is None:
        raise ValueError("Missing manuscript body")
    refs = {r.get("id"): jats.plain(r.find("label")).strip(" .[]()")
            for r in article.xpath("./back//ref[@id][label]")}
    abstract = [jats.render(p, refs) for p in article.xpath(
        "./front/article-meta/abstract[not(@abstract-type) or @abstract-type='abstract']//p | "
        "./front/article-meta/abstract[not(@abstract-type) and not(.//p)]")]
    sections, previous = [], None
    excluded = jats.DROP | {"sub-article", "response", "ack", "app", "p"}
    for p in article.xpath("./body//p"):
        ancestors = list(p.iterancestors())
        if any(jats.local(a) in excluded for a in ancestors):
            continue
        trail = [a for a in reversed(ancestors) if a.tag == "sec"]
        sec = trail[-1] if trail else article.find("body")
        if previous is not sec:
            title, role = "Body", "Other"
            for ancestor in trail:
                heading = ancestor.find("title")
                if heading is not None:
                    title = jats.plain(heading)
                role = section_role((ancestor.get("sec-type") or "") + " " + title, role)
            sections.append(dict(sec_idx=len(sections), raw_title=title, canonical_role=role, paragraphs=[]))
            previous = sec
        text = jats.render(p, refs)
        if text:
            sections[-1]["paragraphs"].append(text)
    text = " ".join(p for s in sections for p in s["paragraphs"])
    counts = [len(article.xpath(".//body//fig")), len(article.xpath(".//body//table-wrap")),
              len(article.xpath(".//supplementary-material")), len(re.findall(r"\bsupplement\w*\b", text, re.I))]
    title = article.find(".//article-meta/title-group/article-title")
    return dict(title=record.get("title") or (jats.render(title, refs) if title is not None else ""),
                abstract_paragraphs=[p for p in abstract if p], sections=[s for s in sections if s["paragraphs"]],
                meta_counts=dict(zip(COUNTS, counts)), fulltext_source="verified_jats")


def full_document(record, originals=None, fetch=False):
    doc = {k: record.get(k, "") for k in ("paper_id", "doi", "pmcid", "title", "discipline", "tier",
                                           "journal_code", "era", "pub_year", "pub_date", "xml_sha256", "source_url")}
    doc["source_api"] = "JATS"
    if "sections" in record:
        doc.update(abstract_paragraphs=record["abstract_paragraphs"], sections=sorted(record["sections"],
                   key=lambda s: s["sec_idx"]), meta_counts=record.get("meta_counts", dict.fromkeys(COUNTS, 0)),
                   fulltext_source="structured_record")
    else:
        digest = record["xml_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid source digest")
        paths = [HERE / "fixtures" / (digest + ".xml.gz")]
        if originals:
            paths.extend(originals / (digest + suffix) for suffix in (".xml.gz", ".xml"))
        path = next((p for p in paths if p.is_file()), None)
        if path:
            payload = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        elif fetch:
            with urlopen(record["source_url"], timeout=60) as response:
                payload = response.read()
        else:
            raise FileNotFoundError(f"{doc['paper_id']} needs verified original {digest}.xml")
        doc.update(from_xml(record, payload))
        if fetch and originals and path is None:
            atomic_write(originals / (digest + ".xml.gz"), gzip.compress(payload, mtime=0))
    if not doc["sections"] or not doc["title"]:
        raise ValueError("A full paper needs a title and body")
    return doc


def slots(doc):
    for i, text in enumerate(doc["abstract_paragraphs"]):
        yield "Abstract", doc["abstract_paragraphs"], i
    for section in doc["sections"]:
        for i in range(len(section["paragraphs"])):
            yield section["raw_title"], section["paragraphs"], i


def manuscript(doc):
    parts = [doc["title"]]
    previous = None
    for index, (heading, group, i) in enumerate(slots(doc)):
        if previous is not group:
            parts.append(heading)
            previous = group
        parts.append(f"[P{index + 1}] {group[i]}")
    return "\n\n".join(parts)

