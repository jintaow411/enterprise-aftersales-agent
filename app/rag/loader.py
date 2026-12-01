"""Markdown knowledge loader with YAML frontmatter parsing and Parent-Child chunking."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Tuple


@dataclass
class ParentChunk:
    parent_id: str
    doc_id: str
    title: str
    status: str
    effective_date: str
    text: str


@dataclass
class ChildChunk:
    chunk_id: str
    parent_id: str
    doc_id: str
    title: str
    status: str
    effective_date: str
    text: str


def parse_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    """Parse minimal YAML frontmatter without requiring PyYAML."""
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta: Dict[str, str] = {}
    for line in parts[1].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, parts[2].strip()


def load_parent_child_chunks(
    kb_dir: Path,
    child_size: int = 220,
    child_overlap: int = 40,
) -> Tuple[Dict[str, ParentChunk], List[ChildChunk]]:
    """Split each markdown doc by H2 sections (Parents) and sliding child windows (Children)."""
    parents: Dict[str, ParentChunk] = {}
    children: List[ChildChunk] = []

    for md_file in sorted(kb_dir.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)
        doc_id = meta.get("doc_id", md_file.stem.upper())
        title = meta.get("title", md_file.stem)
        status = meta.get("status", "active").lower()
        effective_date = meta.get("effective_date", "2026-01-01")

        # Split into parent sections on H2 headers so markdown tables stay intact
        sections = re.split(r"(?=^##\s+)", body, flags=re.MULTILINE)
        sections = [s.strip() for s in sections if s.strip()]
        if not sections:
            sections = [body]

        for sec_idx, sec_text in enumerate(sections):
            parent_id = f"{doc_id}::P{sec_idx}"
            parents[parent_id] = ParentChunk(
                parent_id=parent_id,
                doc_id=doc_id,
                title=title,
                status=status,
                effective_date=effective_date,
                text=sec_text,
            )

            # Sliding window child chunks for fine-grained matching
            step = max(1, child_size - child_overlap)
            if len(sec_text) <= child_size:
                slices = [sec_text]
            else:
                slices = [
                    sec_text[i : i + child_size]
                    for i in range(0, len(sec_text), step)
                    if sec_text[i : i + child_size].strip()
                ]
            for c_idx, c_text in enumerate(slices):
                children.append(
                    ChildChunk(
                        chunk_id=f"{parent_id}::C{c_idx}",
                        parent_id=parent_id,
                        doc_id=doc_id,
                        title=title,
                        status=status,
                        effective_date=effective_date,
                        text=c_text,
                    )
                )

    return parents, children
