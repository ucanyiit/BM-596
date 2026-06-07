from __future__ import annotations

import json
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import List, Tuple

_VM_LOCK = threading.Lock()
_VM_READY = False
_VM_ENV = None

DOCNO_FIELD = "docno"
CONTENTS_FIELD = "contents"


def normalize_docno(docno: str | None) -> str:
    if docno is None:
        return ""
    return " ".join(str(docno).split())


def ensure_lucene_vm() -> None:
    global _VM_READY, _VM_ENV

    if _VM_READY and _VM_ENV is not None:
        _VM_ENV.attachCurrentThread()
        return

    with _VM_LOCK:
        try:
            import lucene  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "pyLucene is not installed in the active Python environment. "
                f"Active interpreter: {sys.executable}. "
                "If you are using uv, install pyLucene into that env or run the "
                "project with a Python environment that already provides lucene. "
                "On macOS arm64, pyLucene may not be available."
            ) from exc

        if not _VM_READY:
            lucene.initVM(vmargs=["-Djava.awt.headless=true"])
            _VM_ENV = lucene.getVMEnv()
            _VM_READY = True
        elif _VM_ENV is None:
            _VM_ENV = lucene.getVMEnv()

    _VM_ENV.attachCurrentThread()


def index_include_head(index_dir: Path) -> bool:
    summary_path = index_dir / "index_summary.json"
    if not summary_path.exists():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return bool(summary.get("include_head", False))


def make_query_parser(field: str = CONTENTS_FIELD):
    ensure_lucene_vm()

    from org.apache.lucene.analysis.standard import StandardAnalyzer  # type: ignore
    from org.apache.lucene.queryparser.classic import QueryParser  # type: ignore

    analyzer = StandardAnalyzer()
    return QueryParser(field, analyzer)


_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}[\]^"~*?:\\/])')


def _simple_escape_query_text(query_text: str) -> str:
    return _LUCENE_SPECIAL.sub(r"\\\1", query_text)


def escape_query_text(query_text: str) -> str:
    try:
        ensure_lucene_vm()
    except RuntimeError:
        return _simple_escape_query_text(query_text)

    from org.apache.lucene.queryparser.classic import QueryParser  # type: ignore

    return QueryParser.escape(query_text)


def normalize_query_text(query_text: str) -> str:
    return " ".join(query_text.split())


def open_lucene_index_writer(index_dir: Path, k1: float, b: float):
    ensure_lucene_vm()

    from java.nio.file import Paths  # type: ignore
    from org.apache.lucene.analysis.standard import StandardAnalyzer  # type: ignore
    from org.apache.lucene.index import IndexWriter, IndexWriterConfig  # type: ignore
    from org.apache.lucene.search.similarities import BM25Similarity  # type: ignore
    from org.apache.lucene.store import FSDirectory  # type: ignore

    directory = FSDirectory.open(Paths.get(str(index_dir)))
    analyzer = StandardAnalyzer()
    config = IndexWriterConfig(analyzer)
    config.setSimilarity(BM25Similarity(k1, b))
    return IndexWriter(directory, config)


@contextmanager
def open_lucene_searcher(index_dir: Path, k1: float, b: float):
    ensure_lucene_vm()

    from java.nio.file import Paths  # type: ignore
    from org.apache.lucene.index import DirectoryReader  # type: ignore
    from org.apache.lucene.search import IndexSearcher  # type: ignore
    from org.apache.lucene.search.similarities import BM25Similarity  # type: ignore
    from org.apache.lucene.store import FSDirectory  # type: ignore

    directory = FSDirectory.open(Paths.get(str(index_dir)))
    reader = DirectoryReader.open(directory)
    searcher = IndexSearcher(reader)
    searcher.setSimilarity(BM25Similarity(k1, b))
    try:
        yield searcher
    finally:
        reader.close()


def weighted_terms_to_query_string(terms: List[Tuple[str, float]]) -> str:
    parts: List[str] = []
    for term, weight in terms:
        if not term:
            continue
        escaped = escape_query_text(term)
        if not escaped.strip():
            continue
        parts.append(f"{escaped}^{weight:.4f}")
    return " ".join(parts)


def run_lucene_query(
    searcher,
    parser,
    query_text: str,
    top_k: int,
    *,
    escape: bool = True,
) -> List[Tuple[str, float]]:
    text = escape_query_text(query_text) if escape else query_text
    query = parser.parse(text)
    top_docs = searcher.search(query, top_k)
    stored_fields = searcher.storedFields()

    results: List[Tuple[str, float]] = []
    seen_docnos: set[str] = set()
    for score_doc in top_docs.scoreDocs:
        doc = stored_fields.document(score_doc.doc)
        docno_str = normalize_docno(doc.get(DOCNO_FIELD))
        if not docno_str or docno_str in seen_docnos:
            continue
        seen_docnos.add(docno_str)
        results.append((docno_str, float(score_doc.score)))
    return results
