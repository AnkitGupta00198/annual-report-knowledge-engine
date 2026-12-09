# Project 2 — Provider-Agnostic Annual Report Knowledge Engine

A Python application for local annual-report PDF extraction, table-aware evidence chunking, provider-independent LLM Q&A, exact page/excerpt citation checks, and a Flask web interface.

## What is implemented

- **Strict local PDF extraction:** PyMuPDF (`fitz`) extracts selectable text and detects tables. The original PDF is never sent to an LLM file API.
- **Table-aware extraction:** tries PyMuPDF's line and text table strategies and selects the better populated multi-column result. Numeric cell spacing such as `6 . 0` is normalized to `6.0`.
- **Table-preserving chunks:** table chunks retain rows and repeat detected one- or two-row headers when splitting at row-group boundaries. Source page and section metadata are retained.
- **Provider adapters:** Groq, OpenAI, Google Gemini, and Anthropic use the same `generate(system_prompt, user_prompt)` interface. Select a provider in `.env`.
- **Grounded Q&A:** local TF-IDF retrieval sends extracted text/table chunks only to the chosen model.
- **Audit validation:** citations must match a retrieved source ID, PDF page, and verbatim excerpt. Financial answers fail closed if the relevant extracted table has no visible year label to align with the requested value.
- **Flask UI:** upload a report, ask questions, and view answers, source pages, and excerpts.

## 1. Setup

Open this folder in Jupyter Notebook or a terminal. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env`. Add a provider key. Do not commit or share `.env`.

### Recommended: Groq

```env
PROVIDER=groq
GROQ_API_KEY=your_real_groq_key
GROQ_MODEL=openai/gpt-oss-120b
```

Create a key at https://console.groq.com/keys. Check your Groq console for current model availability and rate limits. If that model is unavailable to your account, set `GROQ_MODEL` to a model shown by the `/openai/v1/models` endpoint.

### Other providers

```env
PROVIDER=openai
OPENAI_API_KEY=your_real_key
OPENAI_MODEL=gpt-4.1-mini
```

```env
PROVIDER=google
GOOGLE_API_KEY=your_real_key
GEMINI_MODEL=gemini-2.5-flash
```

```env
PROVIDER=anthropic
ANTHROPIC_API_KEY=your_real_key
ANTHROPIC_MODEL=claude-sonnet-4-5
```

## 2. Run the notebook

Open `Project_2_Annual_Report_Knowledge_Engine.ipynb` and run cells from top to bottom. Upload a corporate annual report PDF in the upload section. The assignment targets reports of 100+ pages; the notebook reports the actual page count.

After changing `.env` or editing a provider module, reload the modules or restart the Jupyter kernel before asking questions.

## 3. Run the Flask web interface

After extracting/indexing a PDF in the notebook, run the Flask launch cell and open:

`http://127.0.0.1:5000`

Or launch from a terminal in this folder:

```bash
python app.py
```

## Architecture

```text
Annual Report PDF
  -> PyMuPDF local extraction + table detection
  -> page/section-aware text and table chunks
  -> TF-IDF retrieval
  -> selected LLM provider adapter
  -> JSON answer with source ID/page/excerpt
  -> exact local citation validation
  -> Flask HTML interface
```

## Important validation notes

- **Always spot-check financial statements visually.** PDF table detection can still fail on unusual layouts, merged cells, or scanned pages. If year headers are not preserved, this version deliberately returns `Information not found in the provided document` rather than guessing a value.
- The numeric-spacing cleanup repairs common extraction artifacts; it cannot reconstruct a column relationship that is absent from the PDF text/table structure.
- OCR is not included because the assignment mandates PyMuPDF extraction. Image-only/scanned PDFs may yield no selectable text.
- Citations prove the excerpt exists in extracted source content; they do not independently prove every visual table cell was interpreted correctly.
- Page citations are 1-based PDF page numbers and may differ from printed page numbers.

## Suggested validation questions

1. What was total revenue for the latest financial year shown?
2. What was net profit for the latest financial year shown?
3. What was total assets at year-end?
4. What accounting policy is disclosed for revenue recognition?
5. Ask for a metric absent from the report and verify the exact no-information response.

## Submission checklist

Include this folder's `.py` files, notebook, `templates/`, `requirements.txt`, `.env.example`, and README. Do not include your real `.env`, API key, or a private key in the ZIP. Include the source annual report PDF only if the assignment submission instructions permit it.
