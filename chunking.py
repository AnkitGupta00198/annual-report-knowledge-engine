"""Page-aware chunking that keeps financial tables intact by row groups."""
from __future__ import annotations
import re


def _escape_cell(value: str) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    text = re.sub(r"(?<=\d)\s*([.,])\s*(?=\d)", r"\1", text)
    return text.replace("|", r"\|")


def _rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(_escape_cell(c) for c in row) + " |" for row in normalized]
    if len(normalized) > 1:
        lines.insert(1, "| " + " | ".join("---" for _ in range(width)) + " |")
    return "\n".join(lines)


def _split_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]
    output = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            output.append(paragraph)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        current = ""
        for sentence in sentences:
            if len(sentence) > max_chars:
                if current:
                    output.append(current); current = ""
                output.extend(sentence[i:i + max_chars] for i in range(0, len(sentence), max_chars))
            elif not current:
                current = sentence
            elif len(current) + 1 + len(sentence) <= max_chars:
                current += " " + sentence
            else:
                output.append(current); current = sentence
        if current:
            output.append(current)
    return output


def _header_row_count(rows: list[list[str]]) -> int:
    """Retain multi-line year headers when the table has a separate year row."""
    if len(rows) < 2:
        return 1
    first = " ".join(rows[0]).lower()
    second = " ".join(rows[1]).lower()
    year_pattern = r"(?:fy\s*)?20\d{2}|current year|previous year"
    first_has_year = bool(re.search(year_pattern, first))
    second_has_year = bool(re.search(year_pattern, second))
    first_sparse = sum(bool(x) for x in rows[0]) <= max(1, len(rows[0]) // 2)
    # A blank/sparse title row followed by years is a two-row header.
    if second_has_year and (first_sparse or not first_has_year):
        return 2
    return 1


def build_chunks(extracted: dict, max_text_chars: int = 1800, table_rows_per_chunk: int = 16) -> list[dict]:
    chunks = []
    for page_info in extracted.get("pages", []):
        page_number = int(page_info["page"])
        section = page_info.get("section") or "Unclassified section"
        pending, pending_chars, chunk_no = [], 0, 0

        def flush_text():
            nonlocal pending, pending_chars, chunk_no
            if not pending:
                return
            chunk_no += 1
            chunks.append({"id": f"P{page_number:04d}-C{chunk_no:03d}", "page": page_number,
                           "section": section, "content_type": "text", "content": "\n\n".join(pending).strip()})
            pending, pending_chars = [], 0

        for item in page_info.get("items", []):
            if item["kind"] == "text":
                for piece in _split_text(item.get("text", ""), max_text_chars):
                    if pending and pending_chars + len(piece) > max_text_chars:
                        flush_text()
                    pending.append(piece); pending_chars += len(piece)
                continue
            flush_text()
            rows = item.get("rows", [])
            if not rows:
                continue
            header_count = _header_row_count(rows)
            header_rows = rows[:header_count]
            data_rows = rows[header_count:]
            groups = [data_rows[i:i + table_rows_per_chunk] for i in range(0, len(data_rows), table_rows_per_chunk)] or [[]]
            total_parts = len(groups)
            for part, group in enumerate(groups, 1):
                chunk_no += 1
                table_md = _rows_to_markdown(header_rows + group)
                note = (f"Financial table {item.get('table_number', 1)}; part {part}/{total_parts}; "
                        f"header_rows={header_count}. PDF page={page_number}. "
                        "Each row preserves its original extracted cell order; do not guess missing column labels.")
                chunks.append({"id": f"P{page_number:04d}-C{chunk_no:03d}", "page": page_number,
                               "section": section, "content_type": "table",
                               "table_number": item.get("table_number", 1), "table_part": part,
                               "table_parts": total_parts, "header_rows": header_count,
                               "content": note + "\n" + table_md})
        flush_text()
    return chunks
