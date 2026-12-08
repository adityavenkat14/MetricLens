"""Section labels on knowledge-base chunks (PDF parsing only: no embeddings, no ChromaDB)."""
import re

import pytest

from app.config import get_settings
from app.rag.pipeline import _SECTION_RE, _is_heading, _section_at, chunk_pages, extract_pages


def _heading(line: str) -> bool:
    m = _SECTION_RE.match(line)
    return bool(m) and _is_heading(line, m)


def test_heading_detection():
    assert _heading("7 Discussion")
    assert _heading("A.1 Per-Token Error Probability is Resolution-Limited")
    assert _heading("B Inducing Emergent Abilities in Networks on Vision Tasks")
    assert not _heading("A large model trained on more data")   # ordinary sentence starting with "A"
    assert not _heading("3 models were evaluated on this task.")


def test_section_follows_position_on_page():
    # Text before a mid-page heading keeps the previous page's section; text after it gets the new one.
    headings = [(500, "2 Methods"), (1500, "3 Results")]
    assert _section_at(100, headings, "1 Intro") == "1 Intro"
    assert _section_at(800, headings, "1 Intro") == "2 Methods"
    assert _section_at(2000, headings, "1 Intro") == "3 Results"
    intro = "Intro sentence number one is here. " * 30
    methods = "Method sentence number one is here. " * 30
    page = {"page": 2, "text": intro + "2 Methods " + methods}
    page["headings"] = [(page["text"].index("2 Methods"), "2 Methods")]
    chunks = chunk_pages([{"page": 1, "text": "Opening text of the paper goes here and is long. " * 3,
                           "headings": [(0, "1 Intro")]}, page], "x.pdf")
    p2 = [c.section for c in chunks if c.page == 2]
    assert p2[0] == "1 Intro" and p2[-1] == "2 Methods"


def test_paper_appendix_sections_are_labelled():
    pdf = get_settings().papers_dir / "schaeffer2023_emergent_mirage.pdf"
    if not pdf.exists():
        pytest.skip("paper PDF not downloaded (see README: Research knowledge base)")
    chunks = [c for c in chunk_pages(extract_pages(pdf), pdf.name) if not c.is_references]
    p12 = [c for c in chunks if c.page == 12]
    assert p12 and all(re.match(r"A(\.\d)? ", c.section or "") for c in p12)
    resolution = next(c for c in p12 if "resolution" in c.text.lower())
    assert resolution.section.startswith("A.1")
    assert not any(c.section == "7 Discussion" for c in chunks if c.page >= 12)
