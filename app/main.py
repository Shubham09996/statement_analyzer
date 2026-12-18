"""
FastAPI Backend & REST API for StatementLens AI
(PDF Extraction, Credit Underwriting, FCU Tampering Forensics & RAG Q&A).
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.analyzer import build_analysis_report
from app.forensics import (
    PdfInvalidPasswordError,
    PdfPasswordRequiredError,
    analyze_pdf_forensics,
    unlock_pdf_bytes,
)
from app.ocr_extractor import extract_pdf_with_openai_ocr, looks_like_digital_bank_statement
from app.rag import (
    answer_question_with_rag,
    build_chunks_from_report,
    load_rag_index,
    save_rag_index,
)
from app.security import (
    CACHE_DIR,
    log_audit_event,
    prune_expired_cache,
    read_secure_json,
    sanitize_tenant_id,
    write_secure_json,
)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

STATIC_DIR = BASE_DIR / "static"
SAMPLE_JSON_PATH = BASE_DIR / "BSA-20261204-8BC4821567.json"
JOBS_DIR = CACHE_DIR / "jobs"

_REPORT_STORE: OrderedDict[str, Dict[str, Any]] = OrderedDict()
_REPORT_STORE_MAX = 15
_JOBS: OrderedDict[str, Dict[str, Any]] = OrderedDict()
_JOBS_MAX = 100
_METRICS: Dict[str, Any] = {
    "analyze_requests": 0,
    "rag_queries": 0,
    "cache_hits": 0,
    "errors_total": 0,
    "total_analyze_sec": 0.0,
    "last_analyze_sec": None,
}
_BG_TASKS: set = set()


def _store_report_for_pagination(report: Dict[str, Any], tenant_id: str = "default") -> None:
    rid = report.get("report_id")
    if not rid:
        return
    key = f"{sanitize_tenant_id(tenant_id)}::{rid}"
    _REPORT_STORE[key] = report
    _REPORT_STORE.move_to_end(key)
    while len(_REPORT_STORE) > _REPORT_STORE_MAX:
        _REPORT_STORE.popitem(last=False)


def _save_job_state(job_id: str, state: Dict[str, Any]) -> None:
    _JOBS[job_id] = state
    _JOBS.move_to_end(job_id)
    while len(_JOBS) > _JOBS_MAX:
        _JOBS.popitem(last=False)
    try:
        write_secure_json(JOBS_DIR / f"{job_id}.json", state)
    except Exception:
        pass


def _load_job_state(job_id: str) -> Optional[Dict[str, Any]]:
    if not re.match(r"^[a-f0-9]{16,64}$", job_id or ""):
        return None
    mem = _JOBS.get(job_id)
    if mem is not None:
        return mem
    disk = read_secure_json(JOBS_DIR / f"{job_id}.json")
    if disk:
        _JOBS[job_id] = disk
        _JOBS.move_to_end(job_id)
        return disk
    return None


def _paginate_report_transactions(
    report: Dict[str, Any],
    tx_page: Optional[int],
    tx_page_size: int,
    include_transactions: bool,
) -> Dict[str, Any]:
    if include_transactions and tx_page is None:
        return report
    cloned = dict(report)
    all_txs = report.get("transactions") or []
    total_items = len(all_txs)
    if not include_transactions:
        cloned["transactions"] = []
        cloned["transaction_pagination"] = {
            "page": None,
            "page_size": 0,
            "total_items": total_items,
            "total_pages": 0,
            "has_next": False,
        }
        return cloned
    total_pages = max(1, math.ceil(total_items / tx_page_size))
    page = max(1, min(tx_page or 1, total_pages))
    start = (page - 1) * tx_page_size
    end = start + tx_page_size
    cloned["transactions"] = all_txs[start:end]
    cloned["transaction_pagination"] = {
        "page": page,
        "page_size": tx_page_size,
        "total_items": total_items,
        "total_pages": total_pages,
        "has_next": page < total_pages,
    }
    return cloned


async def _background_rag_index(sha: str, chunks: List[Dict[str, Any]], force: bool = False) -> None:
    try:
        if force or not load_rag_index(sha):
            await asyncio.to_thread(save_rag_index, sha, chunks, None)
    except Exception:
        pass

app = FastAPI(
    title="StatementLens AI API",
    version="1.2.0",
    description=(
        "REST API & Dashboard for bank statement/PDF extraction, Credit underwriting JSON, "
        "FCU PDF tampering forensics, and RAG Q&A. Interactive docs available at /docs."
    ),
)

# Enable CORS so other devices, mobile apps, and external frontends can integrate cleanly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    source_sha256: str = Field(..., description="SHA-256 hash of the analyzed PDF (returned in report.source_sha256)")
    question: str = Field(..., description="Natural-language question to ask about the PDF")
    api_key: Optional[str] = Field(default=None, description="Optional OpenAI API key override")
    model: Optional[str] = Field(default=None, description="Optional OpenAI model override (default gpt-4o-mini)")
    report: Optional[Dict[str, Any]] = Field(default=None, description="Optional full report JSON if not cached on server")


class AnalyzeBase64Request(BaseModel):
    filename: str = Field(default="statement.pdf", description="Original PDF filename")
    pdf_base64: str = Field(..., description="Base64-encoded PDF bytes (raw or data:application/pdf;base64,...)")
    password: Optional[str] = Field(default=None, description="Optional PDF password if the bank statement is encrypted")
    api_key: Optional[str] = Field(default=None, description="Optional OpenAI API key override")
    model: Optional[str] = Field(default=None, description="Optional OpenAI model override (default gpt-4o-mini)")
    use_cache: bool = Field(default=True, description="Reuse cached SHA-256 extraction if available")


def _mask_key(key: str) -> str:
    if not key or len(key) < 12:
        return "not-configured"
    return f"{key[:10]}...{key[-4:]}"


def verify_service_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """
    Optional endpoint protection: if ANALYZER_API_KEY is set in .env,
    external callers must pass `X-API-Key: <key>` or `Authorization: Bearer <key>`.
    """
    required = (os.getenv("ANALYZER_API_KEY") or "").strip()
    if not required:
        return
    token = (x_api_key or "").strip()
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != required:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key / Bearer token.")


async def _run_full_pdf_pipeline(
    pdf_bytes: bytes,
    filename: str,
    password: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    use_cache: bool = True,
    tenant_id: Optional[str] = None,
    token_budget: Optional[int] = None,
) -> Dict[str, Any]:
    safe_tenant = sanitize_tenant_id(tenant_id)
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    if not pdf_bytes.lstrip().startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Please upload a valid PDF file (%PDF header missing).")

    resolved_key = (api_key or "").strip() or (os.getenv("OPENAI_API_KEY") or "").strip()
    if not resolved_key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API key is not configured. Provide api_key or set OPENAI_API_KEY in .env.",
        )

    resolved_model = (model or "").strip() or (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()

    try:
        t0 = time.perf_counter()
        # 1. Inspect original PDF forensics (unlocking encrypted bank PDFs directly in memory)
        pdf_forensics = await asyncio.to_thread(analyze_pdf_forensics, pdf_bytes, password)
        working_pdf_bytes = await asyncio.to_thread(unlock_pdf_bytes, pdf_bytes, password)
        t1 = time.perf_counter()

        # 2. Fast 0-cost pre-check: reject digital non-bank PDFs immediately
        if await asyncio.to_thread(looks_like_digital_bank_statement, working_pdf_bytes) is False:
            log_audit_event("ANALYZE_REJECTED", safe_tenant, pdf_forensics["source_sha256"], "NON_BANK_PDF")
            raise HTTPException(status_code=400, detail="Please upload a valid bank statement PDF.")

        # 3. Cost-efficient hybrid extraction (pass tenant_id & token_budget only if signature accepts or pass directly)
        try:
            ocr_result = await extract_pdf_with_openai_ocr(
                pdf_bytes=working_pdf_bytes,
                api_key=resolved_key,
                model=resolved_model,
                use_cache=use_cache,
                tenant_id=safe_tenant,
                token_budget=token_budget,
            )
        except TypeError:
            # Support mocked extract_pdf_with_openai_ocr in tests with legacy signature
            ocr_result = await extract_pdf_with_openai_ocr(
                pdf_bytes=working_pdf_bytes,
                api_key=resolved_key,
                model=resolved_model,
                use_cache=use_cache,
            )
        t2 = time.perf_counter()

        # 4. Build standardized BSA JSON report
        report = await asyncio.to_thread(
            build_analysis_report,
            ocr_result,
            pdf_forensics,
            filename,
        )

        # 5. Enforce valid bank statement requirement
        if report["metadata"].get("document_type") != "BANK_STATEMENT" or len(report.get("transactions", [])) == 0:
            log_audit_event("ANALYZE_REJECTED", safe_tenant, pdf_forensics["source_sha256"], "EMPTY_OR_NON_STATEMENT")
            raise HTTPException(status_code=400, detail="Please upload a valid bank statement PDF.")

        # Offload RAG index disk persistence / embedding to background task so response returns immediately
        existing_rag = load_rag_index(report["source_sha256"]) if use_cache else None
        if existing_rag:
            report["metadata"]["rag_chunks_indexed"] = len(existing_rag.get("chunks") or [])
            report["metadata"]["rag_indexing_status"] = "READY_CACHED"
        else:
            chunks = build_chunks_from_report(report, ocr_result=ocr_result)
            report["metadata"]["rag_chunks_indexed"] = len(chunks)
            report["metadata"]["rag_indexing_status"] = "BACKGROUND_QUEUED"
            task = asyncio.create_task(_background_rag_index(report["source_sha256"], chunks, not use_cache))
            _BG_TASKS.add(task)
            task.add_done_callback(_BG_TASKS.discard)
        t3 = time.perf_counter()

        total_elapsed = round(t3 - t0, 3)
        report["metadata"]["tenant_id"] = safe_tenant
        report["metadata"]["was_password_protected"] = bool(password)
        report["metadata"]["timings"] = {
            "forensics_sec": round(t1 - t0, 3),
            "extraction_sec": round(t2 - t1, 3),
            "analysis_and_dispatch_sec": round(t3 - t2, 3),
            "total_sec": total_elapsed,
        }
        _METRICS["analyze_requests"] += 1
        if ocr_result.get("cache_hit"):
            _METRICS["cache_hits"] += 1
        _METRICS["total_analyze_sec"] = round(_METRICS["total_analyze_sec"] + total_elapsed, 3)
        _METRICS["last_analyze_sec"] = total_elapsed
        _store_report_for_pagination(report, tenant_id=safe_tenant)
        log_audit_event(
            "ANALYZE_COMPLETE",
            safe_tenant,
            report["source_sha256"],
            report.get("reconciliation_status", "OK"),
            {"tx_count": len(report.get("transactions", [])), "elapsed_sec": total_elapsed},
        )
        return report
    except PdfPasswordRequiredError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "error_code": "PDF_PASSWORD_REQUIRED"})  # type: ignore[return-value]
    except PdfInvalidPasswordError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "error_code": "INVALID_PDF_PASSWORD"})  # type: ignore[return-value]
    except HTTPException:
        raise
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except Exception as exc:
        _METRICS["errors_total"] += 1
        msg = str(exc)
        status_code = 402 if ("no credits remaining" in msg.lower() or "quota exhausted" in msg.lower()) else 500
        raise HTTPException(status_code=status_code, detail=f"Analysis failed: {msg}")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
@app.get("/api/v1/health")
async def health() -> Dict[str, Any]:
    env_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    default_model = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    auth_required = bool((os.getenv("ANALYZER_API_KEY") or "").strip())
    return {
        "status": "ok",
        "version": "1.2.0",
        "openai_configured": bool(env_key),
        "openai_key_masked": _mask_key(env_key),
        "api_auth_enabled": auth_required,
        "default_model": default_model,
        "available_models": ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o", "gpt-4.1"],
        "sample_available": SAMPLE_JSON_PATH.exists(),
    }


@app.get("/api/metrics")
@app.get("/api/v1/metrics", dependencies=[Depends(verify_service_api_key)])
async def runtime_metrics() -> Dict[str, Any]:
    reqs = _METRICS["analyze_requests"]
    return {
        "status": "ok",
        "analyze_requests": reqs,
        "rag_queries": _METRICS["rag_queries"],
        "cache_hits": _METRICS["cache_hits"],
        "errors_total": _METRICS["errors_total"],
        "avg_analyze_sec": round(_METRICS["total_analyze_sec"] / reqs, 3) if reqs else 0.0,
        "last_analyze_sec": _METRICS["last_analyze_sec"],
        "cached_reports_in_memory": len(_REPORT_STORE),
        "background_tasks_active": len(_BG_TASKS),
    }


@app.get("/api/v1/reports/{report_id}/transactions", dependencies=[Depends(verify_service_api_key)])
async def get_paginated_transactions(
    report_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=100, ge=1, le=2000),
    category: Optional[str] = Query(default=None),
    transaction_type: Optional[str] = Query(default=None),
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
) -> Dict[str, Any]:
    key = f"{sanitize_tenant_id(x_tenant_id)}::{report_id}"
    rep = _REPORT_STORE.get(key)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found in tenant pagination cache.")
    txs: List[Dict[str, Any]] = rep.get("transactions") or []
    if category:
        txs = [t for t in txs if (t.get("category") or "").upper() == category.strip().upper()]
    if transaction_type:
        txs = [t for t in txs if (t.get("transaction_type") or "").upper() == transaction_type.strip().upper()]
    total_items = len(txs)
    total_pages = max(1, math.ceil(total_items / page_size))
    safe_page = max(1, min(page, total_pages))
    start = (safe_page - 1) * page_size
    return {
        "report_id": report_id,
        "page": safe_page,
        "page_size": page_size,
        "total_items": total_items,
        "total_pages": total_pages,
        "has_next": safe_page < total_pages,
        "items": txs[start : start + page_size],
    }


@app.get("/api/sample")
@app.get("/api/v1/sample")
async def get_sample_report() -> JSONResponse:
    if not SAMPLE_JSON_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample JSON file not found.")
    with open(SAMPLE_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "tampering_analysis" not in data:
        val = data.get("validation") or {}
        data["tampering_analysis"] = {
            "verdict": "AUTHENTIC",
            "is_edited_or_suspicious": False,
            "risk_score": 0,
            "summary": "Reference sample JSON report (pre-extracted verified bank statement).",
            "pillars": {
                "metadata_and_creator": {"status": "PASS", "creator": "Reference Sample", "producer": "Statement Engine"},
                "structure_and_fonts": {"status": "PASS", "eof_count": 1},
                "mathematical_reconciliation": {
                    "status": "PASS" if val.get("reconciled") else "FAIL",
                    "balance_links_checked": val.get("balance_links_checked", 0),
                    "balance_chain_breaks": val.get("balance_chain_breaks", 0),
                    "reconciled": val.get("reconciled", True),
                },
                "openai_visual_inspection": {"status": "PASS", "pages_flagged": 0, "max_visual_risk_score": 0},
            },
            "findings": [],
        }

    sha = data.get("source_sha256")
    if sha and not load_rag_index(sha):
        chunks = build_chunks_from_report(data)
        save_rag_index(sha, chunks, embeddings=None)
    return JSONResponse(content=data)


@app.post("/api/v1/maintenance/prune-cache", dependencies=[Depends(verify_service_api_key)])
async def prune_cache_endpoint(retention_days: int = Query(default=30, ge=1, le=365)) -> Dict[str, Any]:
    removed = prune_expired_cache(max_age_days=retention_days)
    log_audit_event("CACHE_PRUNE", "system", status="OK", meta={"removed_files": removed, "retention_days": retention_days})
    return {"status": "ok", "removed_files": removed, "retention_days": retention_days}


@app.post("/api/analyze")
@app.post("/api/v1/analyze", dependencies=[Depends(verify_service_api_key)])
async def analyze_pdf(
    file: UploadFile = File(..., description="PDF bank statement"),
    password: Optional[str] = Form(default=None, description="Optional PDF password if encrypted"),
    api_key: Optional[str] = Form(default=None),
    model: Optional[str] = Form(default=None),
    use_cache: bool = Form(default=True),
    tx_page: Optional[int] = Query(default=None, ge=1, description="Optional transaction page for paginated response"),
    tx_page_size: int = Query(default=200, ge=1, le=2000, description="Page size when tx_page is set"),
    include_transactions: bool = Query(default=True, description="Set false to omit full transactions array"),
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
) -> JSONResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted. Please upload a valid bank statement PDF.")
    pdf_bytes = await file.read()
    result = await _run_full_pdf_pipeline(
        pdf_bytes=pdf_bytes,
        filename=file.filename,
        password=password,
        api_key=api_key,
        model=model,
        use_cache=use_cache,
        tenant_id=x_tenant_id,
    )
    if isinstance(result, JSONResponse):
        return result
    return JSONResponse(content=_paginate_report_transactions(result, tx_page, tx_page_size, include_transactions))


@app.post("/api/v1/analyze-base64", dependencies=[Depends(verify_service_api_key)])
async def analyze_pdf_base64(req: AnalyzeBase64Request) -> JSONResponse:
    """Analyze a PDF sent as base64 inside a JSON payload (ideal for mobile/webhook integrations)."""
    if req.filename and not req.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted. Please upload a valid bank statement PDF.")
    raw_b64 = req.pdf_base64.strip()
    if "," in raw_b64 and raw_b64.lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        pdf_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 PDF payload.")

    result = await _run_full_pdf_pipeline(
        pdf_bytes=pdf_bytes,
        filename=req.filename or "statement.pdf",
        password=req.password,
        api_key=req.api_key,
        model=req.model,
        use_cache=req.use_cache,
    )
    if isinstance(result, JSONResponse):
        return result
    return JSONResponse(content=result)


async def _execute_async_analysis_job(
    job_id: str,
    pdf_bytes: bytes,
    filename: str,
    password: Optional[str],
    api_key: Optional[str],
    model: Optional[str],
    use_cache: bool,
    tenant_id: str,
    created_at: float,
) -> None:
    try:
        res = await _run_full_pdf_pipeline(
            pdf_bytes=pdf_bytes,
            filename=filename,
            password=password,
            api_key=api_key,
            model=model,
            use_cache=use_cache,
            tenant_id=tenant_id,
        )
        if isinstance(res, JSONResponse):
            try:
                body = json.loads(res.body.decode("utf-8"))
            except Exception:
                body = {"detail": "Analysis failed."}
            _save_job_state(
                job_id,
                {
                    "job_id": job_id,
                    "status": "FAILED",
                    "tenant_id": tenant_id,
                    "filename": filename,
                    "created_at": created_at,
                    "updated_at": time.time(),
                    "status_code": res.status_code,
                    "error_code": body.get("error_code"),
                    "detail": body.get("detail") or "Analysis failed.",
                },
            )
            return

        _save_job_state(
            job_id,
            {
                "job_id": job_id,
                "status": "COMPLETED",
                "tenant_id": tenant_id,
                "filename": filename,
                "created_at": created_at,
                "updated_at": time.time(),
                "result": res,
            },
        )
    except HTTPException as exc:
        _save_job_state(
            job_id,
            {
                "job_id": job_id,
                "status": "FAILED",
                "tenant_id": tenant_id,
                "filename": filename,
                "created_at": created_at,
                "updated_at": time.time(),
                "status_code": exc.status_code,
                "error_code": None,
                "detail": exc.detail,
            },
        )
    except Exception as exc:
        _save_job_state(
            job_id,
            {
                "job_id": job_id,
                "status": "FAILED",
                "tenant_id": tenant_id,
                "filename": filename,
                "created_at": created_at,
                "updated_at": time.time(),
                "status_code": 500,
                "error_code": None,
                "detail": f"Analysis failed: {exc}",
            },
        )


def _enqueue_analysis_job(
    pdf_bytes: bytes,
    filename: str,
    password: Optional[str],
    api_key: Optional[str],
    model: Optional[str],
    use_cache: bool,
    tenant_id: Optional[str],
) -> JSONResponse:
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    if not pdf_bytes.lstrip().startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Please upload a valid PDF file (%PDF header missing).")
    resolved_key = (api_key or "").strip() or (os.getenv("OPENAI_API_KEY") or "").strip()
    if not resolved_key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API key is not configured. Provide api_key or set OPENAI_API_KEY in .env.",
        )

    safe_tenant = sanitize_tenant_id(tenant_id)
    job_id = uuid.uuid4().hex
    now_ts = time.time()
    _save_job_state(
        job_id,
        {
            "job_id": job_id,
            "status": "PROCESSING",
            "tenant_id": safe_tenant,
            "filename": filename,
            "created_at": now_ts,
            "updated_at": now_ts,
        },
    )
    task = asyncio.create_task(
        _execute_async_analysis_job(
            job_id=job_id,
            pdf_bytes=pdf_bytes,
            filename=filename,
            password=password,
            api_key=api_key,
            model=model,
            use_cache=use_cache,
            tenant_id=safe_tenant,
            created_at=now_ts,
        )
    )
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "PROCESSING",
            "poll_url": f"/api/v1/jobs/{job_id}",
        },
    )


@app.post("/api/analyze-async")
@app.post("/api/v1/analyze-async", dependencies=[Depends(verify_service_api_key)])
async def analyze_pdf_async(
    file: UploadFile = File(..., description="PDF bank statement"),
    password: Optional[str] = Form(default=None, description="Optional PDF password if encrypted"),
    api_key: Optional[str] = Form(default=None),
    model: Optional[str] = Form(default=None),
    use_cache: bool = Form(default=True),
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
) -> JSONResponse:
    """Queue PDF analysis in the background and return a job_id immediately (avoids proxy timeouts on large PDFs)."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted. Please upload a valid bank statement PDF.")
    pdf_bytes = await file.read()
    return _enqueue_analysis_job(
        pdf_bytes=pdf_bytes,
        filename=file.filename,
        password=password,
        api_key=api_key,
        model=model,
        use_cache=use_cache,
        tenant_id=x_tenant_id,
    )


@app.post("/api/v1/analyze-base64-async", dependencies=[Depends(verify_service_api_key)])
async def analyze_pdf_base64_async(
    req: AnalyzeBase64Request,
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
) -> JSONResponse:
    """Queue base64 PDF analysis in the background and return a job_id immediately."""
    if req.filename and not req.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted. Please upload a valid bank statement PDF.")
    raw_b64 = req.pdf_base64.strip()
    if "," in raw_b64 and raw_b64.lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        pdf_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 PDF payload.")
    return _enqueue_analysis_job(
        pdf_bytes=pdf_bytes,
        filename=req.filename or "statement.pdf",
        password=req.password,
        api_key=req.api_key,
        model=req.model,
        use_cache=req.use_cache,
        tenant_id=x_tenant_id,
    )


@app.get("/api/jobs/{job_id}")
@app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(verify_service_api_key)])
async def get_analysis_job_status(
    job_id: str,
    tx_page: Optional[int] = Query(default=None, ge=1, description="Optional transaction page for paginated response"),
    tx_page_size: int = Query(default=200, ge=1, le=2000, description="Page size when tx_page is set"),
    include_transactions: bool = Query(default=True, description="Set false to omit full transactions array"),
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
) -> JSONResponse:
    """Poll status and retrieve the completed report for an async PDF analysis job."""
    job = _load_job_state(job_id)
    if not job or job.get("tenant_id") != sanitize_tenant_id(x_tenant_id):
        raise HTTPException(status_code=404, detail="Analysis job not found.")

    status = job.get("status", "PROCESSING")
    elapsed = round(max(0.0, (job.get("updated_at") if status != "PROCESSING" else time.time()) - float(job.get("created_at") or time.time())), 2)

    if status == "PROCESSING":
        return JSONResponse(
            status_code=200,
            content={"job_id": job_id, "status": "PROCESSING", "elapsed_sec": elapsed},
        )
    if status == "FAILED":
        return JSONResponse(
            status_code=200,
            content={
                "job_id": job_id,
                "status": "FAILED",
                "elapsed_sec": elapsed,
                "status_code": job.get("status_code", 500),
                "error_code": job.get("error_code"),
                "detail": job.get("detail") or "Analysis failed.",
            },
        )

    rep = job.get("result") or {}
    return JSONResponse(
        status_code=200,
        content={
            "job_id": job_id,
            "status": "COMPLETED",
            "elapsed_sec": elapsed,
            "result": _paginate_report_transactions(rep, tx_page, tx_page_size, include_transactions),
        },
    )


@app.post("/api/ask")
@app.post("/api/v1/ask", dependencies=[Depends(verify_service_api_key)])
async def ask_pdf_rag(req: AskRequest) -> JSONResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        _METRICS["rag_queries"] += 1
        result = await answer_question_with_rag(
            sha256=req.source_sha256,
            question=req.question.strip(),
            report=req.report,
            api_key=req.api_key,
            model=req.model,
        )
        return JSONResponse(content=result)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        _METRICS["errors_total"] += 1
        msg = str(exc)
        status_code = 402 if ("no credits remaining" in msg.lower() or "quota exhausted" in msg.lower()) else 500
        raise HTTPException(status_code=status_code, detail=f"RAG query failed: {msg}")
