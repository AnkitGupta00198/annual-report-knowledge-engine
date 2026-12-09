"""Local PDF extraction with PyMuPDF text and table detection."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    # Repair PDF glyph spacing inside numeric cells: '6 . 0' -> '6.0'.
    text = re.sub(r"(?<=\d)\s*([.,])\s*(?=\d)", r"\1", text)
    # Repair split numeric tokens such as '1 6.8' -> '16.8', but not ordinary prose.
    text = re.sub(r"(?<![A-Za-z])\b(\d)(?:\s+(\d))+(\s*[.,]\s*\d+)",
                  lambda m: re.sub(r"\s+", "", m.group(0)), text)
    return text


def _overlap_ratio(a: tuple, b: tuple) -> float:
    ax0, ay0, ax1, ay1 = map(float, a)
    bx0, by0, bx1, by1 = map(float, b)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    return (iw * ih) / area_a if area_a else 0.0


def _table_rows(table) -> list[list[str]]:
    try:
        raw_rows = table.extract()
    except Exception:
        return []
    rows = []
    for raw_row in raw_rows or []:
        row = [_clean_text(cell) for cell in (raw_row or [])]
        if any(row):
            rows.append(row)
    return rows


def _table_quality(tables) -> float:
    """Prefer the table strategy yielding stable multi-column, populated rows."""
    score = 0.0
    for table in tables:
        rows = _table_rows(table)
        if not rows:
            continue
        widths = [len(row) for row in rows]
        populated = sum(bool(cell) for row in rows for cell in row)
        total = sum(widths) or 1
        score += min(max(widths), 12) * 1.5
        score += min(len(rows), 30) * 0.5
        score += 5 * populated / total
        if len(set(widths)) == 1:
            score += 2
    return score


def _find_tables(page) -> list:
    candidates = []
    for strategy in ("lines", "text"):
        try:
            kwargs = {} if strategy == "lines" else {"strategy": "text"}
            found = page.find_tables(**kwargs)
            tables = list(found.tables)
            if tables:
                candidates.append(tables)
        except Exception:
            continue
    return max(candidates, key=_table_quality) if candidates else []


def _section_heading(page, previous: str) -> str:
    candidates = []
    try:
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                text = _clean_text("".join(s.get("text", "") for s in spans))
                if not (4 <= len(text) <= 110):
                    continue
                size = max((float(s.get("size", 0)) for s in spans), default=0)
                bold = any("bold" in str(s.get("font", "")).lower() for s in spans)
                if size >= 12 or (bold and size >= 10.5):
                    y0 = float(line.get("bbox", [0, 0, 0, 0])[1])
                    candidates.append((y0, size, text))
    except Exception:
        return previous or "Unclassified section"
    candidates = [c for c in candidates if c[0] < float(page.rect.height) * 0.75]
    return sorted(candidates, key=lambda x: x[0])[-1][2] if candidates else (previous or "Unclassified section")


def extract_pdf(pdf_path: str | Path) -> dict:
    """Extract selectable text and table rows; page numbers are 1-based."""
    path = Path(pdf_path)
    if not path.exists() or path.suffix.lower() != ".pdf":
        raise ValueError("Please provide a valid PDF file path.")
    try:
        document = fitz.open(path)
    except Exception as exc:
        raise ValueError(f"Could not open the PDF: {exc}") from exc

    pages, previous_section = [], "Unclassified section"
    try:
        if document.is_encrypted:
            raise ValueError("The PDF is password-protected. Please provide an unlocked PDF.")
        metadata = document.metadata or {}
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            section = _section_heading(page, previous_section)
            if section != "Unclassified section":
                previous_section = section
            tables = _find_tables(page)
            table_boxes = [tuple(t.bbox) for t in tables]
            items = []
            for table_index, table in enumerate(tables, start=1):
                rows = _table_rows(table)
                if rows:
                    bbox = tuple(table.bbox)
                    items.append({"kind": "table", "y": float(bbox[1]), "x": float(bbox[0]),
                                  "table_number": table_index, "rows": rows})
            for block in page.get_text("blocks", sort=True):
                if len(block) < 5:
                    continue
                x0, y0, x1, y1, raw_text = block[:5]
                text = str(raw_text or "").strip()
                if not text:
                    continue
                bbox = (x0, y0, x1, y1)
                if any(_overlap_ratio(bbox, tb) > 0.25 for tb in table_boxes):
                    continue
                items.append({"kind": "text", "y": float(y0), "x": float(x0), "text": text})
            items.sort(key=lambda item: (item["y"], item["x"]))
            pages.append({"page": page_number, "section": section, "items": items,
                          "has_text": bool(items),
                          "table_count": sum(i["kind"] == "table" for i in items)})
        char_count = sum(len(i.get("text", "")) + sum(len(c) for r in i.get("rows", []) for c in r)
                         for p in pages for i in p["items"])
        if not char_count:
            raise ValueError("No selectable text or tables were extracted. The PDF may be scanned/image-only.")
        return {"metadata": {"file_name": path.name, "title": metadata.get("title") or path.stem,
                "author": metadata.get("author") or "", "page_count": len(document),
                "extracted_characters": char_count, "extraction_library": f"PyMuPDF {fitz.VersionBind}"},
                "pages": pages}
    finally:
        document.close()
