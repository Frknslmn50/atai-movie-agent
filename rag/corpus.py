"""The RAG document collection as chunks, cached after the first parse.

The documents are not in the repository (like the dataset): a folder holds
the AI Act (EUR-Lex XHTML), the encyclical Magnifica Humanitas (vatican.va
HTML) and the course script (PDF). Files are recognised by what they are,
not by their names. Parsing the script's PDF takes about a minute, so the
chunks are cached as JSON next to the documents (or in the repository's
`.cache/`, or the temp folder); the cache records the size of every source
file and is rebuilt when one changes. A folder that holds only the cache
file works too.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time

from rag.act import parse_act
from rag.chunks import ACT, ENCYCLICAL, SCRIPT, Chunk
from rag.encyclical import parse_encyclical
from rag.script import parse_script

logger = logging.getLogger(__name__)

CACHE_FILENAME = "rag_corpus.json"
PARSER_VERSION = 4  # raise when a parser changes, so old caches are rebuilt
REPO_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")
_HTML = (".html", ".htm", ".xhtml", ".xml")


def classify_file(path: str) -> str | None:
    """ACT, ENCYCLICAL or SCRIPT from a look at the file; None for anything else."""
    lower = path.lower()
    if lower.endswith(".pdf"):
        return SCRIPT
    if not lower.endswith(_HTML):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(400_000)
    except OSError:
        return None
    if "eli-subdivision" in head and "2024/1689" in head:
        return ACT
    if "magnifica humanitas" in head.lower():
        return ENCYCLICAL
    return None


def find_sources(rag_dir: str) -> dict[str, str]:
    """{source: path} for the documents found in `rag_dir` (first file of each kind)."""
    sources: dict[str, str] = {}
    try:
        names = sorted(os.listdir(rag_dir))
    except OSError:
        return sources
    for name in names:
        path = os.path.join(rag_dir, name)
        if os.path.isfile(path):
            kind = classify_file(path)
            if kind and kind not in sources:
                sources[kind] = path
    return sources


def _stamp(sources: dict[str, str]) -> dict:
    files = {kind: [os.path.basename(path), os.path.getsize(path)] for kind, path in sorted(sources.items())}
    return {"version": PARSER_VERSION, "files": files}


def _cache_paths(rag_dir: str) -> list[str]:
    return [
        os.path.join(rag_dir, CACHE_FILENAME),
        os.path.join(REPO_CACHE_DIR, CACHE_FILENAME),
        os.path.join(tempfile.gettempdir(), "atai_" + CACHE_FILENAME),
    ]


def _read_cache(path: str, stamp: dict | None) -> list[Chunk] | None:
    """The cached chunks if they were made from these files (`stamp` None: any cache of this version)."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if stamp is not None and data.get("stamp") != stamp:
            return None
        if data.get("stamp", {}).get("version") != PARSER_VERSION:
            return None
        return [Chunk(**row) for row in data["chunks"]]
    except FileNotFoundError:
        return None
    except Exception:
        logger.warning("Ignoring unreadable RAG corpus cache %s", path, exc_info=True)
        return None


def _write_cache(rag_dir: str, stamp: dict, chunks: list[Chunk]) -> None:
    payload = {"stamp": stamp, "chunks": [chunk.to_json() for chunk in chunks]}
    for path in _cache_paths(rag_dir):
        tmp = path + ".tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp, path)
            logger.info("Wrote RAG corpus cache %s", path)
            return
        except OSError:
            if os.path.exists(tmp):
                os.remove(tmp)


def parse_sources(sources: dict[str, str]) -> list[Chunk]:
    """Parse the found documents; one that fails is logged and left out."""
    chunks: list[Chunk] = []
    for kind in (ACT, ENCYCLICAL, SCRIPT):
        path = sources.get(kind)
        if not path:
            continue
        started = time.perf_counter()
        try:
            if kind == SCRIPT:
                parsed = parse_script(path)
            else:
                with open(path, encoding="utf-8", errors="replace") as f:
                    parsed = (parse_act if kind == ACT else parse_encyclical)(f.read())
        except Exception:
            logger.exception("Could not parse %s; it is left out of the RAG corpus.", path)
            continue
        logger.info("Parsed %s: %d chunks in %.1fs", os.path.basename(path), len(parsed), time.perf_counter() - started)
        chunks += parsed
    return chunks


def load_corpus(rag_dir: str, use_cache: bool = True) -> list[Chunk]:
    """All chunks of the documents in `rag_dir` ([] when there are none)."""
    sources = find_sources(rag_dir)
    if not sources:
        # No documents here, but maybe a cache file copied from another machine.
        cached = _read_cache(os.path.join(rag_dir, CACHE_FILENAME), None) if use_cache else None
        return cached or []
    stamp = _stamp(sources)
    if use_cache:
        for path in _cache_paths(rag_dir):
            cached = _read_cache(path, stamp)
            if cached is not None:
                logger.info("Loaded RAG corpus cache %s (%d chunks)", path, len(cached))
                return cached
    chunks = parse_sources(sources)
    if chunks and use_cache:
        _write_cache(rag_dir, stamp, chunks)
    return chunks
