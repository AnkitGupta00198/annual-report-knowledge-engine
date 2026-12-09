"""Flask web interface for the Annual Report Knowledge Engine."""
from __future__ import annotations

import os
import threading
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from chunking import build_chunks
from extraction import extract_pdf
from qa_engine import answer_question
from storage import DATA_DIR, load_index, save_index

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 120 * 1024 * 1024  # 120 MB upload limit

chunks, metadata = load_index()
state = {"chunks": chunks, "metadata": metadata}
state_lock = threading.RLock()


@app.get("/")
def home():
    with state_lock:
        current_metadata = dict(state["metadata"])
        chunk_count = len(state["chunks"])
    return render_template("index.html", metadata=current_metadata, chunk_count=chunk_count)


@app.get("/api/status")
def status():
    with state_lock:
        return jsonify({"metadata": state["metadata"], "chunk_count": len(state["chunks"])})


@app.post("/upload")
def upload_pdf():
    uploaded = request.files.get("pdf")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Select an annual report PDF first."}), 400
    if Path(uploaded.filename).suffix.lower() != ".pdf":
        return jsonify({"error": "Only PDF files are accepted."}), 400

    filename = secure_filename(uploaded.filename) or "annual_report.pdf"
    pdf_path = UPLOAD_DIR / filename
    uploaded.save(pdf_path)

    try:
        extracted = extract_pdf(pdf_path)
        new_chunks = build_chunks(extracted)
        if not new_chunks:
            raise ValueError("The PDF did not produce any usable text/table chunks.")
        save_index(new_chunks, extracted["metadata"])
        with state_lock:
            state["chunks"] = new_chunks
            state["metadata"] = extracted["metadata"]
        return jsonify({
            "message": "PDF extracted and indexed locally.",
            "metadata": extracted["metadata"],
            "chunk_count": len(new_chunks),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/ask")
def ask():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    with state_lock:
        current_chunks = list(state["chunks"])
    if not current_chunks:
        return jsonify({"error": "Upload and extract an annual report PDF before asking a question."}), 400
    try:
        result = answer_question(question, current_chunks)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False, use_reloader=False)
