from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Iterable, Iterator, List

import ir_measures


DOC_PATTERN = re.compile(r"<DOC>(.*?)</DOC>", re.DOTALL | re.IGNORECASE)
TOP_PATTERN = re.compile(r"<top>(.*?)</top>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class APDocument:
    docno: str
    text: str
    head: str

    @property
    def combined_text(self) -> str:
        return f"{self.head}\n{self.text}".strip()


@dataclass(frozen=True)
class Topic:
    topic_id: str
    title: str
    desc: str
    narr: str


@dataclass(frozen=True)
class ParseStats:
    files_seen: int
    docs_parsed: int
    docs_skipped: int


def _extract_tag_values(block: str, tag: str) -> List[str]:
    pattern = re.compile(rf"<{tag}>(.*?)</{tag}>", re.DOTALL | re.IGNORECASE)
    values = []
    for value in pattern.findall(block):
        cleaned = " ".join(value.split())
        if cleaned:
            values.append(cleaned)
    return values


def _extract_topic_field(block: str, field: str, stop_markers: Iterable[str]) -> str:
    start_match = re.search(rf"<{field}>", block, re.IGNORECASE)
    if not start_match:
        return ""
    start = start_match.end()
    remaining = block[start:]
    stop_positions = []
    for marker in stop_markers:
        marker_match = re.search(rf"<{marker}>", remaining, re.IGNORECASE)
        if marker_match:
            stop_positions.append(marker_match.start())
    end = min(stop_positions) if stop_positions else len(remaining)
    value = remaining[:end]
    return " ".join(value.split())


def parse_ap_collection(coll_dir: Path) -> tuple[Iterator[APDocument], ParseStats]:
    files = sorted(path for path in coll_dir.iterdir() if path.is_file())
    docs: List[APDocument] = []
    skipped = 0
    for file_path in files:
        content = file_path.read_text(encoding="latin-1")
        for doc_block in DOC_PATTERN.findall(content):
            docno_values = _extract_tag_values(doc_block, "DOCNO")
            text_values = _extract_tag_values(doc_block, "TEXT")
            head_values = _extract_tag_values(doc_block, "HEAD")
            if not docno_values or not text_values:
                skipped += 1
                continue
            docs.append(
                APDocument(
                    docno=docno_values[0],
                    text="\n".join(text_values),
                    head="\n".join(head_values),
                )
            )
    stats = ParseStats(files_seen=len(files), docs_parsed=len(docs), docs_skipped=skipped)
    return iter(docs), stats


def parse_topics(topics_path: Path) -> Dict[str, Topic]:
    text = topics_path.read_text(encoding="latin-1")
    topics: Dict[str, Topic] = {}

    for block in TOP_PATTERN.findall(text):
        num_match = re.search(r"<num>\s*(\d+)", block, re.IGNORECASE)
        if not num_match:
            continue
        topic_id = num_match.group(1).strip()
        title = _extract_topic_field(block, "title", ["desc", "narr", "/top"])
        desc = _extract_topic_field(block, "desc", ["narr", "/top"])
        narr = _extract_topic_field(block, "narr", ["/top"])
        topics[topic_id] = Topic(topic_id=topic_id, title=title, desc=desc, narr=narr)

    return topics


def parse_qrels(qrels_path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    with qrels_path.open("r", encoding="latin-1") as handle:
        for qrel in ir_measures.read_trec_qrels(handle):
            qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance
    return qrels
