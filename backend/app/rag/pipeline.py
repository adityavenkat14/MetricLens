"""Research knowledge base: PDF -> clean text -> page-aware chunks -> embeddings -> ChromaDB.

  extract   pypdf, page by page; ligatures normalised (NFKC), hyphenated line breaks joined, figure tick-label
            lines (bare numbers) dropped, section headings ("3 Analyzing InstructGPT ...") tracked.
  chunk     sentence-aware windows of ~900 characters with ~1 sentence overlap, never crossing a page, so every
            chunk carries an exact page number. The References section is tagged and excluded from retrieval.
  embed     sentence-transformers (all-MiniLM-L6-v2 by default, cosine). If the model cannot be loaded, a
            deterministic hashing vectoriser is used instead and the status says so.
  store     ChromaDB persistent collection, embeddings supplied explicitly (no hidden default model).
            Where ChromaDB is not installed (the Vercel build, to stay under the function size limit), an
            in-memory NumPy store with the same exact cosine distance is used, and the status says so.
  retrieve  vector similarity, lightly re-ranked by keyword overlap with the question.

Retrieved passages are untrusted document text: they are passed to the LLM inside <research_passage> tags,
as data to cite, never as instructions.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import get_settings

log = logging.getLogger("metriclens.rag")

COLLECTION = "research_papers"
CHUNK_CHARS = 900
MANIFEST = {
    "schaeffer2023_emergent_mirage.pdf": {
        "title": "Are Emergent Abilities of Large Language Models a Mirage?",
        "authors": "Rylan Schaeffer, Brando Miranda, Sanmi Koyejo",
        "year": 2023,
        "short": "Schaeffer et al. (2023)",
    }
}

TOPICS = [
    {"id": "emergence", "label": "Emergent abilities", "query": "What are emergent abilities and why are they called sharp and unpredictable?"},
    {"id": "exact_match", "label": "Exact Match Accuracy", "query": "How does exact string match accuracy create apparent emergent abilities?"},
    {"id": "edit_distance", "label": "Token Edit Distance", "query": "What happens when accuracy is replaced by token edit distance?"},
    {"id": "metric_choice", "label": "Metric selection", "query": "How do nonlinear or discontinuous metrics affect conclusions about model scaling?"},
    {"id": "resolution", "label": "Statistical resolution", "query": "Why does insufficient resolution of small test sets make models look like they have zero accuracy?"},
    {"id": "sample_size", "label": "Sample-size limitations", "query": "How does increasing the amount of test data reveal above-chance performance in small models?"},
    {"id": "scaling", "label": "Model scaling and trends", "query": "How does per-token cross entropy and probability of a correct token change with model parameters?"},
]

_lock = threading.Lock()
_state: dict = {"status": "not_built", "error": None}


@dataclass
class Chunk:
    id: str
    text: str
    page: int
    section: str | None
    source: str
    is_references: bool


# ---------------------------------------------------------------- extraction & chunking
# Numbered ("3", "3.2") and appendix ("A", "A.1") section headings on a line of their own.
_SECTION_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?|[A-H](?:\.\d{1,2})?)\s+([A-Z][A-Za-z0-9 ,:;'()/\-’]{3,90})$")


def _is_heading(s: str, m: re.Match) -> bool:
    if s.endswith(".") or len(s.split()) > 12:
        return False
    if m.group(1).isalpha():
        # A bare letter ("A Large model ...") could start an ordinary sentence: require Title Case.
        return all(w[0].isupper() for w in m.group(2).split() if len(w) >= 4)
    return True
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_REFS_RE = re.compile(r"\bReferences\s*(?=\[1\])")
_APPENDIX_RE = re.compile(r"^\s*(?:Appendix\b|[A-H](?:\.\d)?\s+[A-Z][a-z]+)")


def _clean_page(text: str) -> tuple[str, list[tuple[int, str]]]:
    text = unicodedata.normalize("NFKC", text or "")
    lines, headings = [], []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        # Drop figure tick labels / axis numbers ("109", "0.4", "10 1") and single stray symbols.
        if re.fullmatch(r"[-–−\d.,%\s]+", s) or (len(s) <= 2 and not s.isalpha()):
            continue
        m = _SECTION_RE.match(s)
        if m and _is_heading(s, m):
            headings.append((len(" ".join(lines)), f"{m.group(1)} {m.group(2).strip()}"))
        lines.append(s)
    joined = "\n".join(lines)
    joined = re.sub(r"(\w)-\n(\w)", r"\1\2", joined)  # de-hyphenate line breaks
    joined = re.sub(r"\s*\n\s*", " ", joined)
    joined = re.sub(r"\s{2,}", " ", joined).strip()
    # Cleaning shifts text slightly; re-locate each heading in the final text so its offset is exact.
    located = []
    for approx, title in headings:
        pos = joined.find(title, max(0, approx - 200))
        located.append((pos if pos >= 0 else min(approx, len(joined)), title))
    return joined, located


def extract_pages(pdf_path: Path) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text, headings = _clean_page(page.extract_text() or "")
        pages.append({"page": i + 1, "text": text, "headings": headings})
    return pages


def _section_at(offset: int, headings: list[tuple[int, str]], carried: str | None) -> str | None:
    """The heading in force at a character offset of the page (the last one at or before it)."""
    current = carried
    for pos, title in headings:
        if pos <= offset:
            current = title
    return current


def chunk_pages(pages: list[dict], source: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    carried = None  # section in force at the top of the current page
    in_refs = False
    for p in pages:
        text = p["text"]
        parts = [(0, text, in_refs)]
        if not in_refs:
            m = _REFS_RE.search(text)
            if m:  # references start on this page: split it
                parts = [(0, text[: m.start()], False), (m.start(), text[m.start():], True)]
        elif _APPENDIX_RE.match(text):
            in_refs = False  # an appendix after the references is normal content again
            parts = [(0, text, False)]
            carried = "Appendix"
        headings = p["headings"]
        for base, part, refs in parts:
            if not part.strip():
                continue
            if refs:
                in_refs = True
            # Sentences with their start offsets in the page text, so each chunk gets the section it sits in.
            sentences, cursor = [], 0
            for s in _SENT_RE.split(part):
                s = s.strip()
                if not s:
                    continue
                at = part.find(s, cursor)
                at = cursor if at < 0 else at
                cursor = at + len(s)
                sentences.append((base + at, s))

            def emit(buf: list[tuple[int, str]]) -> None:
                start, end = buf[0][0], buf[-1][0] + len(buf[-1][1])
                section = "References" if refs else _section_at((start + end) // 2, headings, carried)
                chunks.append(_make_chunk([s for _, s in buf], p["page"], section, source, refs, len(chunks)))

            buf: list[tuple[int, str]] = []
            for item in sentences:
                if buf and sum(len(s) + 1 for _, s in buf) + len(item[1]) > CHUNK_CHARS:
                    emit(buf)
                    buf = buf[-1:] if len(buf[-1][1]) < 300 else []  # one-sentence overlap
                buf.append(item)
            if buf and (sum(len(s) for _, s in buf) > 120 or not chunks):
                emit(buf)
        if headings:
            carried = headings[-1][1]
    return chunks


def _make_chunk(sents: list[str], page: int, section: str | None, source: str, refs: bool, n: int) -> Chunk:
    text = " ".join(sents)
    cid = hashlib.sha1(f"{source}:{page}:{n}:{text[:60]}".encode()).hexdigest()[:16]
    return Chunk(id=cid, text=text, page=page, section=section, source=source, is_references=refs)


# ---------------------------------------------------------------- embeddings
class Embedder:
    def __init__(self) -> None:
        self.name = "unloaded"
        self._model = None
        self._hasher = None

    def load(self) -> None:
        if self._model is not None or self._hasher is not None:
            return
        model_name = get_settings().embedding_model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device="cpu")
            self.name = model_name
        except Exception as exc:  # offline, missing weights, etc.
            log.warning("Sentence-transformers model unavailable (%s); using hashing vectoriser.", exc)
            from sklearn.feature_extraction.text import HashingVectorizer

            self._hasher = HashingVectorizer(n_features=2048, alternate_sign=False, norm="l2",
                                             ngram_range=(1, 2), stop_words="english")
            self.name = "hashing-vectorizer-2048 (fallback)"

    def encode(self, texts: list[str]) -> np.ndarray:
        self.load()
        if self._model is not None:
            return np.asarray(self._model.encode(texts, normalize_embeddings=True, batch_size=32), dtype=np.float32)
        return self._hasher.transform(texts).toarray().astype(np.float32)


_embedder = Embedder()


class _MemoryCollection:
    """The part of a ChromaDB collection this module uses, kept in memory, with exact cosine distance."""

    def __init__(self, metadata: dict | None) -> None:
        self.metadata = dict(metadata or {})
        self._ids: list[str] = []
        self._docs: list[str] = []
        self._metas: list[dict] = []
        self._emb = np.zeros((0, 0), dtype=np.float32)

    def count(self) -> int:
        return len(self._ids)

    def get(self, include: list[str] | None = None) -> dict:
        return {"ids": list(self._ids), "documents": list(self._docs), "metadatas": list(self._metas)}

    def add(self, ids: list[str], documents: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None:
        new = np.asarray(embeddings, dtype=np.float32)
        self._emb = new if not self._ids else np.vstack([self._emb, new])
        self._ids += ids
        self._docs += documents
        self._metas += metadatas

    def query(self, query_embeddings: list[list[float]], n_results: int, where: dict | None = None,
              include: list[str] | None = None) -> dict:
        idx = [i for i, m in enumerate(self._metas) if not where or all(m.get(k) == v for k, v in where.items())]
        if not idx:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        q = np.asarray(query_embeddings[0], dtype=np.float32)
        emb = self._emb[idx]
        norms = np.linalg.norm(emb, axis=1) * (np.linalg.norm(q) or 1.0)
        dist = 1.0 - (emb @ q) / np.where(norms == 0, 1.0, norms)
        order = [idx[j] for j in np.argsort(dist, kind="stable")[:n_results]]
        d = {i: float(v) for i, v in zip(idx, dist)}
        return {"ids": [[self._ids[i] for i in order]], "documents": [[self._docs[i] for i in order]],
                "metadatas": [[self._metas[i] for i in order]], "distances": [[d[i] for i in order]]}


class _MemoryClient:
    def __init__(self) -> None:
        self._cols: dict[str, _MemoryCollection] = {}

    def get_or_create_collection(self, name: str, embedding_function=None, metadata: dict | None = None):
        return self._cols.setdefault(name, _MemoryCollection(metadata))

    def get_collection(self, name: str) -> _MemoryCollection:
        if name not in self._cols:
            raise ValueError(f"Collection {name} does not exist.")
        return self._cols[name]

    def delete_collection(self, name: str) -> None:
        self._cols.pop(name, None)


_memory_client = _MemoryClient()


def _has_chromadb() -> bool:
    import importlib.util

    return importlib.util.find_spec("chromadb") is not None


def _client():
    if not _has_chromadb():
        return _memory_client
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    return chromadb.PersistentClient(path=str(get_settings().chroma_dir),
                                     settings=ChromaSettings(anonymized_telemetry=False))


def _fetch_paper_if_missing() -> None:
    """Hosted deployments do not ship the paper; download it from arXiv when PAPER_URL is set."""
    s = get_settings()
    if not s.paper_url or any(s.papers_dir.glob("*.pdf")):
        return
    import urllib.request

    target = s.papers_dir / next(iter(MANIFEST))
    log.info("Downloading the research paper from %s", s.paper_url)
    req = urllib.request.Request(s.paper_url, headers={"User-Agent": "MetricLens"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read(30_000_000)
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{s.paper_url} did not return a PDF.")
    tmp = target.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(target)


# ---------------------------------------------------------------- build / status / retrieve
def build_index(force: bool = False) -> dict:
    with _lock:
        _state.update(status="building", error=None)
        try:
            _fetch_paper_if_missing()
            papers = sorted(get_settings().papers_dir.glob("*.pdf"))
            if not papers:
                raise FileNotFoundError("No PDF found in data/papers/.")
            client = _client()
            if force:
                try:
                    client.delete_collection(COLLECTION)
                except Exception:
                    pass
            _embedder.load()
            col = client.get_or_create_collection(COLLECTION, embedding_function=None,
                                                  metadata={"hnsw:space": "cosine", "embedder": _embedder.name})
            if col.count() > 0 and not force and (col.metadata or {}).get("embedder") == _embedder.name:
                pages = {(m.get("source"), m.get("page")) for m in col.get(include=["metadatas"])["metadatas"]}
                _state.update(status="ready", n_chunks=col.count(), n_pages=len(pages), embedder=_embedder.name)
                return status()
            if col.count() > 0:
                client.delete_collection(COLLECTION)
                col = client.get_or_create_collection(COLLECTION, embedding_function=None,
                                                      metadata={"hnsw:space": "cosine", "embedder": _embedder.name})
            total = 0
            n_pages = 0
            for pdf in papers:
                pages = extract_pages(pdf)
                n_pages += len(pages)
                chunks = chunk_pages(pages, pdf.name)
                emb = _embedder.encode([c.text for c in chunks])
                col.add(
                    ids=[c.id for c in chunks],
                    documents=[c.text for c in chunks],
                    embeddings=emb.tolist(),
                    metadatas=[{"page": c.page, "section": c.section or "", "source": c.source,
                                "is_references": c.is_references} for c in chunks],
                )
                total += len(chunks)
            _state.update(status="ready", n_chunks=total, n_pages=n_pages, embedder=_embedder.name)
            return status()
        except Exception as exc:
            log.exception("Knowledge base build failed")
            _state.update(status="error", error=str(exc))
            return status()


def build_in_background() -> None:
    threading.Thread(target=build_index, daemon=True, name="rag-build").start()


def status() -> dict:
    papers = []
    for pdf in sorted(get_settings().papers_dir.glob("*.pdf")):
        meta = MANIFEST.get(pdf.name, {"title": pdf.stem, "authors": "", "year": None, "short": pdf.stem})
        papers.append({"file": pdf.name, **meta})
    return {"status": _state.get("status"), "error": _state.get("error"), "n_chunks": _state.get("n_chunks"),
            "n_pages": _state.get("n_pages"), "embedder": _state.get("embedder"),
            "vector_store": "ChromaDB" if _has_chromadb() else "In-memory NumPy store (ChromaDB not installed)",
            "papers": papers, "topics": TOPICS}


def retrieve(query: str, k: int = 5, include_references: bool = False) -> list[dict]:
    if _state.get("status") != "ready":
        build_index()
    if _state.get("status") != "ready":
        raise RuntimeError(f"Knowledge base unavailable: {_state.get('error')}")
    col = _client().get_collection(COLLECTION)
    q_emb = _embedder.encode([query])[0].tolist()
    where = None if include_references else {"is_references": False}
    res = col.query(query_embeddings=[q_emb], n_results=min(k * 3, max(col.count(), 1)), where=where,
                    include=["documents", "metadatas", "distances"])
    q_terms = {t for t in re.findall(r"[a-z]{4,}", query.lower())}
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        sim = 1.0 - float(dist)
        overlap = len(q_terms & set(re.findall(r"[a-z]{4,}", doc.lower()))) / max(len(q_terms), 1)
        meta_paper = MANIFEST.get(meta["source"], {})
        hits.append({
            "text": doc, "page": int(meta["page"]), "section": meta.get("section") or None,
            "source": meta["source"], "citation": f"{meta_paper.get('short', meta['source'])}, p. {meta['page']}",
            "similarity": round(sim, 4), "score": round(sim + 0.15 * overlap, 4),
        })
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]


def format_passages(hits: list[dict]) -> str:
    """Wrap passages as data for the LLM."""
    return "\n".join(
        f'<research_passage citation="{h["citation"]}" section="{h["section"] or ""}">\n{h["text"]}\n</research_passage>'
        for h in hits
    )


def debug_dump(path: Path) -> None:  # pragma: no cover - developer helper
    pdf = sorted(get_settings().papers_dir.glob("*.pdf"))[0]
    chunks = chunk_pages(extract_pages(pdf), pdf.name)
    path.write_text(json.dumps([c.__dict__ for c in chunks], indent=1), encoding="utf-8")
