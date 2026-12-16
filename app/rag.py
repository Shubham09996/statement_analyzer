"""
Cost-Efficient RAG (Retrieval-Augmented Generation) Engine for Any PDF.

Indexes both extracted page text (digital text or Vision OCR) and structured
JSON sections (overview, tampering forensics, monthly trends, risk indicators,
transactions) into semantic chunks cached by source_sha256.

Retrieval uses OpenAI `text-embedding-3-small` (single batched embedding call,
cached on disk) with automatic local BM25/TF-IDF fallback if embeddings are
unavailable, followed by a single compact `gpt-4o-mini` answer call over only
the top-K retrieved chunks.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI, AuthenticationError, RateLimitError

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
EMBEDDING_MODEL = "text-embedding-3-small"

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "and", "or",
    "this", "that", "these", "those", "it", "its", "as", "if", "what", "which",
    "who", "how", "when", "where", "why", "can", "could", "should", "would",
    "do", "does", "did", "me", "my", "please", "tell", "about", "any", "all",
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9_.-]+", (text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _cosine(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return dot / (n1 * n2)


def _split_text_chunks(text: str, max_chars: int = 1200, overlap: int = 150) -> List[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        # Prefer breaking at newline or space
        if end < len(cleaned):
            nl = cleaned.rfind("\n", start + max_chars // 2, end)
            if nl != -1:
                end = nl
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return [c for c in chunks if c]


def build_chunks_from_report(
    report: Dict[str, Any],
    ocr_result: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Build semantic chunks from the extracted PDF pages and structured JSON report."""
    chunks: List[Dict[str, Any]] = []
    cid = 1

    def add_chunk(section: str, page: Optional[int], text: str) -> None:
        nonlocal cid
        t = (text or "").strip()
        if not t:
            return
        chunks.append(
            {
                "chunk_id": f"C{cid:04d}",
                "section": section,
                "page": page,
                "text": t,
            }
        )
        cid += 1

    meta = report.get("metadata") or {}
    summary = report.get("summary") or {}
    overview = report.get("overview") or {}

    # 1. Overview & Metadata chunk
    overview_lines = [
        f"Document: {meta.get('filename', 'PDF')} (type={meta.get('document_type', 'UNKNOWN')})",
        f"Bank: {summary.get('bank_name') or meta.get('bank_name')} | Account: {meta.get('account_number_masked')} ({meta.get('account_type')}) | IFSC: {meta.get('ifsc')} | Branch: {meta.get('branch')}",
        f"Period: {summary.get('period_start')} to {summary.get('period_end')} ({summary.get('months_covered')} months)",
        f"Opening Balance: {summary.get('opening_balance')} | Closing Balance: {summary.get('closing_balance')} | Net Cash Flow: {summary.get('net_cash_flow')}",
        f"Total Credits: {summary.get('total_credits')} ({overview.get('credit_count')} txns) | Total Debits: {summary.get('total_debits')} ({overview.get('debit_count')} txns)",
        f"Average Daily Balance: {overview.get('average_daily_balance')} | Reconciliation: {overview.get('reconciliation_status')}",
    ]
    add_chunk("overview", 1, "\n".join(overview_lines))

    # 2. Tampering & Validation chunk
    tamp = report.get("tampering_analysis") or {}
    val = report.get("validation") or {}
    tamp_lines = [
        f"PDF Authenticity Verdict: {tamp.get('verdict', 'UNKNOWN')} (Risk Score: {tamp.get('risk_score', 0)}/100)",
        f"Summary: {tamp.get('summary', '')}",
        f"Reconciled: {val.get('reconciled')} | Balance links checked: {val.get('balance_links_checked')} | Breaks: {val.get('balance_chain_breaks')}",
        f"Creator/Producer: {tamp.get('pillars', {}).get('metadata_and_creator', {}).get('creator')} / {tamp.get('pillars', {}).get('metadata_and_creator', {}).get('producer')}",
    ]
    for f in tamp.get("findings") or []:
        tamp_lines.append(f"- [{f.get('severity')}] {f.get('title')} (Page {f.get('page')}): {f.get('description')}")
    for c in val.get("checks") or []:
        tamp_lines.append(f"- Check {c.get('name')}: passed={c.get('passed')} ({c.get('message')})")
    add_chunk("tampering_and_validation", 1, "\n".join(tamp_lines))

    # 3. Monthly, Categories, Income & Risk chunk
    monthly = report.get("monthly") or []
    if monthly:
        m_lines = ["Monthly Cashflow Summary:"]
        for m in monthly[:24]:
            m_lines.append(
                f"- {m.get('label', m.get('month'))}: Credits={m.get('total_credits')}, Debits={m.get('total_debits')}, Net={m.get('net_cash_flow')}, ADB={m.get('average_daily_balance')}"
            )
        add_chunk("monthly_summary", None, "\n".join(m_lines))

    exp = report.get("expenses") or {}
    inc = report.get("income") or {}
    cat_lines = ["Expense Categories & Income Sources:"]
    for c in (exp.get("categories") or [])[:12]:
        cat_lines.append(f"- Category {c.get('label')}: {c.get('amount')} ({c.get('pct_of_debits')}%, {c.get('count')} txns)")
    for d in (exp.get("top_destinations") or [])[:8]:
        cat_lines.append(f"- Top Destination {d.get('destination')}: {d.get('amount')} ({d.get('count')} txns)")
    for s in (inc.get("top_income_sources") or [])[:8]:
        cat_lines.append(f"- Top Income Source {s.get('source')}: {s.get('amount')} ({s.get('count')} txns)")
    if inc.get("salary_like"):
        cat_lines.append(f"- Salary-like: {inc['salary_like'].get('description')}")
    add_chunk("income_and_expenses", None, "\n".join(cat_lines))

    risks = report.get("risk_indicators") or []
    bounces = report.get("bounces") or {}
    emi = report.get("emi") or {}
    if risks or bounces.get("return_charge_count") or emi.get("emi_detected"):
        r_lines = [
            f"EMI Detected: {emi.get('emi_detected')} | Total Repayment Debits: {emi.get('total_repayment_debits')}",
            f"Bounced/Return Charges: count={bounces.get('return_charge_count', 0)}, total={bounces.get('return_charges_total', '0.00')}",
        ]
        for r in risks:
            r_lines.append(f"- Risk [{r.get('severity')}] {r.get('title')}: {r.get('description')}")
        add_chunk("risks_emi_bounces", None, "\n".join(r_lines))

    # 4. General document summaries (for invoices, contracts, etc.)
    for gd in report.get("general_document") or []:
        gd_text = (
            f"Page {gd.get('page')} Title: {gd.get('title')}\n"
            f"Summary: {gd.get('summary')}\n"
            f"Fields: {json.dumps(gd.get('key_fields') or {}, ensure_ascii=False)}"
        )
        add_chunk("general_document", gd.get("page"), gd_text)

    # 5. Raw PDF page text chunks (if available from extraction)
    raw_pages_added = set()
    if ocr_result:
        for p in ocr_result.get("pages") or []:
            pnum = p.get("page_number")
            raw_t = (p.get("raw_text") or "").strip()
            if raw_t:
                raw_pages_added.add(pnum)
                for part in _split_text_chunks(raw_t, max_chars=1200, overlap=150):
                    add_chunk("page_text", pnum, f"[Page {pnum} Text]\n{part}")

    # 6. Transactions grouped by page (great when raw_text isn't present, e.g. sample JSON)
    txs = report.get("transactions") or []
    if txs:
        by_page: Dict[int, List[str]] = {}
        for t in txs:
            pg = int(t.get("source_page") or 1)
            amt = t["credit"] if t["transaction_type"] == "CREDIT" else t["debit"]
            line = (
                f"{t['id']} | {t['date']} | {t['transaction_type']} {amt} | "
                f"Bal={t.get('balance')} | {t.get('category')} | {t.get('counterparty') or ''} | {t['narration']}"
            )
            by_page.setdefault(pg, []).append(line)

        for pg in sorted(by_page.keys()):
            if pg in raw_pages_added and len(by_page[pg]) <= 40:
                # Still include normalized transactions if small, or skip duplicates? Keeping normalized transactions helps exact numeric Q&A!
                pass
            joined = "\n".join(by_page[pg])
            for part in _split_text_chunks(joined, max_chars=1300, overlap=120):
                add_chunk("transactions", pg, f"[Page {pg} Transactions]\n{part}")

    return chunks


def _rag_cache_path(sha256: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", sha256)
    return CACHE_DIR / f"rag_{safe}.json"


def save_rag_index(
    sha256: str,
    chunks: List[Dict[str, Any]],
    embeddings: Optional[List[List[float]]] = None,
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_sha256": sha256,
        "has_embeddings": embeddings is not None and len(embeddings) == len(chunks),
        "chunks": chunks,
        "embeddings": embeddings,
    }
    with open(_rag_cache_path(sha256), "w", encoding="utf-8") as f:
        json.dump(payload, f)


def load_rag_index(sha256: str) -> Optional[Dict[str, Any]]:
    path = _rag_cache_path(sha256)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


async def _embed_texts(client: AsyncOpenAI, texts: List[str]) -> Optional[List[List[float]]]:
    """Batch embed chunks in minimal API calls (max 100 per batch)."""
    try:
        vectors: List[List[float]] = []
        for i in range(0, len(texts), 100):
            batch = [t[:6000] for t in texts[i : i + 100]]
            resp = await client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
            vectors.extend([d.embedding for d in resp.data])
        return vectors
    except Exception:
        return None


def _bm25_retrieve(question: str, chunks: List[Dict[str, Any]], top_k: int = 5) -> List[Tuple[int, float]]:
    """Fast local BM25-like lexical retrieval (0 API cost fallback)."""
    q_tokens = _tokenize(question)
    if not q_tokens:
        return [(i, 1.0) for i in range(min(top_k, len(chunks)))]

    doc_tokens = [_tokenize(c["text"]) for c in chunks]
    n_docs = len(doc_tokens)
    avg_dl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)
    df: Counter = Counter()
    for dt in doc_tokens:
        for tok in set(dt):
            df[tok] += 1

    k1 = 1.5
    b = 0.75
    scored: List[Tuple[int, float]] = []
    for idx, dt in enumerate(doc_tokens):
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for qt in q_tokens:
            if tf[qt] == 0:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            num = tf[qt] * (k1 + 1.0)
            den = tf[qt] + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * (num / den)
        # Small boost for overview/tampering chunks on general questions
        if chunks[idx]["section"] in ("overview", "tampering_and_validation"):
            score += 0.15
        scored.append((idx, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


async def answer_question_with_rag(
    sha256: str,
    question: str,
    report: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Retrieve top-K relevant PDF chunks and answer user question via gpt-4o-mini."""
    resolved_key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError("OpenAI API key is missing. Configure it in .env or API Settings.")
    resolved_model = (model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()

    index_data = load_rag_index(sha256)
    if not index_data:
        if not report:
            raise ValueError("Document index not found. Analyze or load a PDF first.")
        chunks = build_chunks_from_report(report)
        save_rag_index(sha256, chunks, embeddings=None)
        index_data = {"chunks": chunks, "has_embeddings": False, "embeddings": None}

    chunks: List[Dict[str, Any]] = index_data["chunks"]
    if not chunks:
        raise ValueError("No searchable content was indexed for this PDF.")

    client = AsyncOpenAI(api_key=resolved_key)
    retrieval_method = "bm25_local"
    top_hits: List[Tuple[int, float]] = []

    # Build vector embeddings once if missing & small enough (<= 250 chunks), then cache
    embeddings = index_data.get("embeddings")
    if not index_data.get("has_embeddings") and len(chunks) <= 250:
        embeddings = await _embed_texts(client, [c["text"] for c in chunks])
        if embeddings:
            save_rag_index(sha256, chunks, embeddings=embeddings)

    if embeddings and len(embeddings) == len(chunks):
        q_vec_list = await _embed_texts(client, [question])
        if q_vec_list:
            q_vec = q_vec_list[0]
            scored = [(i, _cosine(q_vec, embeddings[i])) for i in range(len(chunks))]
            scored.sort(key=lambda x: x[1], reverse=True)
            top_hits = scored[:top_k]
            retrieval_method = "openai_embeddings"

    if not top_hits:
        top_hits = _bm25_retrieve(question, chunks, top_k=top_k)
        retrieval_method = "bm25_local_fallback"

    retrieved_chunks = [chunks[i] for i, _ in top_hits]
    context_block = "\n\n---\n\n".join(
        f"[{c['chunk_id']} | Section: {c['section']} | Page: {c.get('page') or 'N/A'}]\n{c['text']}"
        for c in retrieved_chunks
    )

    try:
        resp = await client.chat.completions.create(
            model=resolved_model,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful financial & document analyst. Answer the user's question using ONLY "
                        "the retrieved PDF context below. Cite page numbers or sections like [Page 1] when possible. "
                        "If the answer is not in the retrieved context, say so clearly."
                    ),
                },
                {
                    "role": "user",
                    "content": f"RETRIEVED CONTEXT:\n{context_block}\n\nQUESTION: {question}",
                },
            ],
        )
    except AuthenticationError as exc:
        raise PermissionError(f"OpenAI API key rejected (401): {exc}") from exc
    except RateLimitError as exc:
        msg = str(exc)
        if "insufficient_quota" in msg or "no credits remaining" in msg.lower():
            raise RuntimeError(
                "OpenAI API quota exhausted (no credits remaining on this API key). "
                "Add billing credits on platform.openai.com or paste a funded key in API Settings."
            ) from exc
        raise

    answer = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    return {
        "answer": answer,
        "retrieval_method": retrieval_method,
        "model_used": resolved_model,
        "chunks_indexed": len(chunks),
        "sources": [
            {
                "chunk_id": chunks[idx]["chunk_id"],
                "section": chunks[idx]["section"],
                "page": chunks[idx].get("page"),
                "score": round(float(score), 4),
                "preview": chunks[idx]["text"][:220] + ("..." if len(chunks[idx]["text"]) > 220 else ""),
            }
            for idx, score in top_hits
        ],
        "token_usage": {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
            "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
        },
    }
