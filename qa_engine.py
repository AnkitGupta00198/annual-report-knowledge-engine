"""Retrieval, grounded answer generation, and strict citation validation."""
from __future__ import annotations
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from providers import create_provider

NO_INFO = "Information not found in the provided document"
SYSTEM_PROMPT = f"""You are an audit-oriented annual-report question-answering engine.
Use ONLY the supplied extracted evidence. Never use outside knowledge or assumptions.
If the evidence is missing, ambiguous, or does not clearly map a financial figure to its
financial-year column, answer exactly: {NO_INFO}

FINANCIAL TABLE RULES:
- Treat each markdown table row as one line item and each cell as its original column.
- Read the column headers before reading values. Never select a number just because it is
  adjacent to the requested line item.
- For 'latest financial year', identify the latest year explicitly shown in the same table.
- If year headers are absent, malformed, or cannot be aligned to the requested value, return
  the exact no-information sentence. Do not guess from the order of numbers.
- Preserve units (₹, Rs., crore, million, etc.) and distinguish standalone from consolidated.

Every factual answer needs at least one citation. Cite only supplied source IDs and PDF pages.
For every citation, provide an exact excerpt copied verbatim from the source content.
Do not invent, paraphrase, or alter excerpts.

Return valid JSON only:
{{"answer":"answer text or exact no-information sentence",
 "citations":[{{"source_id":"P0001-C001","page":1,"excerpt":"exact copied excerpt"}}],
 "status":"answered" or "not_found"}}
If not found, citations must be [] and status must be "not_found"."""


def _normalise_for_match(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _is_financial_question(question: str) -> bool:
    return bool(re.search(r"\b(revenue|income|profit|loss|assets?|liabilit(?:y|ies)|cash flow|equity|debt|expenses?|turnover|eps|earnings)\b", question, re.I))


def retrieve(question: str, chunks: list[dict], top_k: int = 10) -> list[dict]:
    if not chunks:
        return []
    documents = [str(c.get("content", "")) for c in chunks]
    if not any(documents):
        return []
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode", sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(documents)
        query_vector = vectorizer.transform([question])
        scores = cosine_similarity(query_vector, matrix).flatten()
    except ValueError:
        return []

    # Financial table rows are especially important for financial-metric questions.
    financial = _is_financial_question(question)
    ranked = []
    for index, score in enumerate(scores):
        content = documents[index]
        boost = 0.0
        if financial and chunks[index].get("content_type") == "table":
            boost += 0.12
        if financial and re.search(r"\b(revenue|profit|assets?|liabilit(?:y|ies)|cash flow|turnover)\b", content, re.I):
            boost += 0.18
        if re.search(r"\b20\d{2}\b", content):
            boost += 0.025
        final_score = float(score) + boost
        if final_score > 0:
            ranked.append((final_score, index))
    ranked.sort(reverse=True)
    results = []
    for score, index in ranked[:top_k]:
        item = dict(chunks[index])
        item["score"] = round(score, 5)
        results.append(item)
    return results


def _parse_json(raw: str) -> dict:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("The model did not return valid JSON. Try the question again.")
        value = json.loads(raw[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("The model returned an unexpected response format.")
    return value


def _financial_evidence_has_year_alignment(question: str, sources: list[dict]) -> bool:
    """Fail closed when financial metric evidence has no visible year labels.

    This prevents a plausible-looking amount being returned from a row whose year columns
    were lost during PDF table extraction.
    """
    if not _is_financial_question(question):
        return True
    table_sources = [s for s in sources if s.get("content_type") == "table"]
    if not table_sources:
        # Narrative evidence may explicitly state the metric and period together.
        combined = "\n".join(s.get("content", "") for s in sources)
        return bool(re.search(r"\b20\d{2}\b", combined))
    metric = re.search(r"\b(revenue|income|profit|loss|assets?|liabilit(?:y|ies)|cash flow|turnover)\b", question, re.I)
    relevant_tables = [s for s in table_sources if not metric or re.search(metric.group(0), s.get("content", ""), re.I)]
    if not relevant_tables:
        return True  # Let the model decide from narrative evidence.
    return any(re.search(r"\b(?:FY\s*)?20\d{2}\b", s.get("content", ""), re.I) for s in relevant_tables)


def answer_question(question: str, chunks: list[dict], provider=None) -> dict:
    question = (question or "").strip()
    if not question:
        raise ValueError("Enter a question about the uploaded annual report.")
    sources = retrieve(question, chunks)
    if not sources:
        return {"answer": NO_INFO, "citations": [], "status": "not_found", "retrieved_sources": []}

    # Do not ask the LLM to guess a financial year/value where table extraction lost headers.
    if not _financial_evidence_has_year_alignment(question, sources):
        return {"answer": NO_INFO, "citations": [], "status": "not_found",
                "audit_note": "Financial metric rows were found, but the extracted evidence did not preserve a year label that can be aligned to the value.",
                "retrieved_sources": [{"id": s["id"], "page": s["page"], "score": s["score"]} for s in sources]}

    evidence_blocks = [
        f"[SOURCE_ID: {s['id']} | PDF_PAGE: {s['page']} | SECTION: {s.get('section', '')} | TYPE: {s.get('content_type', 'text')}]\n{s['content']}"
        for s in sources
    ]
    user_prompt = (f"QUESTION:\n{question}\n\nEXTRACTED EVIDENCE (locally extracted from the PDF):\n\n" +
                   "\n\n---\n\n".join(evidence_blocks) +
                   "\n\nAnswer only from these sources. Follow the financial table rules and return the required JSON.")
    llm = provider or create_provider()
    parsed = _parse_json(llm.generate(SYSTEM_PROMPT, user_prompt))
    answer = str(parsed.get("answer", "")).strip()
    citations = parsed.get("citations", [])
    if not isinstance(citations, list):
        citations = []
    if answer == NO_INFO or str(parsed.get("status", "")).lower() == "not_found":
        return {"answer": NO_INFO, "citations": [], "status": "not_found",
                "retrieved_sources": [{"id": s["id"], "page": s["page"], "score": s["score"]} for s in sources]}

    source_map = {s["id"]: s for s in sources}
    validated, invalid = [], False
    for citation in citations:
        if not isinstance(citation, dict):
            invalid = True; continue
        source_id = str(citation.get("source_id", ""))
        source = source_map.get(source_id)
        excerpt = str(citation.get("excerpt", "")).strip()
        try:
            cited_page = int(citation.get("page"))
        except (TypeError, ValueError):
            cited_page = -1
        excerpt_ok = source is not None and len(excerpt) >= 8 and _normalise_for_match(excerpt) in _normalise_for_match(source.get("content", ""))
        if source is None or cited_page != int(source["page"]) or not excerpt_ok:
            invalid = True; continue
        validated.append({"source_id": source_id, "page": cited_page, "excerpt": excerpt, "section": source.get("section", "")})

    if invalid or not validated or not answer:
        return {"answer": NO_INFO, "citations": [], "status": "not_found",
                "audit_note": "The generated response did not pass exact source/page citation validation.",
                "retrieved_sources": [{"id": s["id"], "page": s["page"], "score": s["score"]} for s in sources]}
    return {"answer": answer, "citations": validated, "status": "answered",
            "retrieved_sources": [{"id": s["id"], "page": s["page"], "score": s["score"]} for s in sources]}
