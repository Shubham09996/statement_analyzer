"""End-to-end verification tests for StatementLens AI (Fast Table, Hybrid OCR, Forensics, Cache, RAG)."""

import hashlib
import io
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf as fitz
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

from app.analyzer import build_analysis_report
from app.forensics import analyze_pdf_forensics
from app.main import app
from app.ocr_extractor import CACHE_DIR, extract_pdf_with_openai_ocr, inspect_pdf_pages
from app.rag import _bm25_retrieve, build_chunks_from_report
from app.table_parser import extract_digital_statement_tables


def make_authentic_pdf(num_pages: int = 1) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle("Bank Statement")
    c.setAuthor("Core Banking System")
    c.setCreator("Finacle Reporting Engine")
    for p in range(1, num_pages + 1):
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, 790, f"HDFC BANK LTD - STATEMENT OF ACCOUNT (Page {p})")
        c.setFont("Helvetica", 10)
        c.drawString(50, 770, "Account Holder: RAHUL SHARMA    Account No: XXXXXX4821    Account Type: SAVINGS")
        c.drawString(50, 755, "IFSC: HDFC0000240    Branch: Indiranagar, Bengaluru    Currency: INR")
        c.drawString(50, 740, "Statement Period: 01/10/2026 to 15/10/2026    Opening Balance: 50000.00")
        c.line(50, 728, 550, 728)
        c.setFont("Helvetica-Bold", 9)
        c.drawString(50, 712, "Date         Narration                         Debit         Credit        Balance")
        rows = [
            ("02/10/2026", "UPI/SWIGGY FOOD ORDER", "450.00", "0.00", "49550.00"),
            ("05/10/2026", "NEFT/SALARY ACME CORP LTD", "0.00", "85000.00", "134550.00"),
            ("08/10/2026", "UPI/RENT LANDLORD", "22000.00", "0.00", "112550.00"),
            ("12/10/2026", "ATM CASH WDL BANGALORE", "5000.00", "0.00", "107550.00"),
            ("13/10/2026", "UPI/BLINKIT GROCERY", "1200.00", "0.00", "106350.00"),
            ("14/10/2026", "UPI/UBER RIDE", "350.00", "0.00", "106000.00"),
            ("15/10/2026", "UPI/ZOMATO ORDER", "500.00", "0.00", "105500.00"),
        ]
        c.setFont("Helvetica", 9)
        y = 692
        for d, n, db, cr, bal in rows:
            c.drawString(50, y, d)
            c.drawString(115, y, n)
            c.drawRightString(355, y, db)
            c.drawRightString(430, y, cr)
            c.drawRightString(520, y, bal)
            y -= 20
        c.line(50, y - 5, 550, y - 5)
        c.drawString(50, y - 22, "Closing Balance: 105500.00   Total Debits: 29500.00   Total Credits: 85000.00")
        c.showPage()
    c.save()
    return buf.getvalue()


def make_union_bank_53_page_pdf() -> bytes:
    """Create a 53-page Union Bank style PDF (52 transaction pages + 1 banner page 53)."""
    buf = io.BytesIO()
    doc_rl = SimpleDocTemplate(buf, pagesize=A4, topMargin=24, bottomMargin=24)
    styles = getSampleStyleSheet()
    data = [["Date", "Transaction\nId", "Remarks", "Debit\nAmount(₹)", "Credit\nAmount(₹)", "Balance(₹)"]]
    bal = 16237.83
    for i in range(25):
        if i % 3 == 0:
            amt = 100.00
            bal += amt
            db, cr = "", f"{amt:.2f}(Cr)"
            rem = "IMPSAB/624611951997/LABHKARI FINCAP\nPRI/9015032535"
        else:
            amt = 30.00
            bal -= amt
            db, cr = f"{amt:.2f}(Dr)", ""
            rem = "UPIAR/148560902702/DR/SANIDUL /UBIN\n/9380406248-5@a"
        data.append(["03-09-\n2026", f"U12578{i:03d}", rem, db, cr, f"{bal:.2f}(Cr)"])
    t = Table(data, colWidths=[50, 75, 190, 65, 65, 70])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 6.5), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    doc_rl.build([Paragraph("Union Bank of India - Savings Account - Page 1 of 53 - IFSC: UBIN0908665", styles["Normal"]), t])

    # Build 52 pages + page 53 banner
    src = fitz.open(stream=buf.getvalue(), filetype="pdf")
    assert len(src) == 1
    big = fitz.open()
    for _ in range(52):
        big.insert_pdf(src)
    p53 = big.new_page(width=595, height=842)
    p53.insert_text((450, 810), "Savings Account\nPage 53 of 53", fontsize=9)
    out = big.tobytes()
    src.close()
    big.close()
    return out


def make_hdfc_style_50_page_pdf() -> bytes:
    """Create a 50-page HDFC/SBI-style PDF with 'Withdrawal Amt.' / 'Deposit Amt.' / 'Closing Balance' headers."""
    buf = io.BytesIO()
    doc_rl = SimpleDocTemplate(buf, pagesize=A4, topMargin=24, bottomMargin=24)
    styles = getSampleStyleSheet()
    data = [["Date", "Narration", "Chq./Ref.No.", "Value Dt", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"]]
    bal = 100000.00
    for i in range(20):
        if i % 4 == 0:
            bal += 5000.00
            data.append(["01/11/26", "NEFT CR-ACME CORP", f"REF{i:04d}", "01/11/26", "", "5,000.00", f"{bal:,.2f}"])
        else:
            bal -= 250.00
            data.append(["02/11/26", "UPI-ZOMATO ORDER", f"REF{i:04d}", "02/11/26", "250.00", "", f"{bal:,.2f}"])
    t = Table(data, colWidths=[50, 145, 65, 50, 68, 68, 72])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 6.5)]))
    doc_rl.build([Paragraph("HDFC BANK - Statement of Account", styles["Normal"]), t])

    src = fitz.open(stream=buf.getvalue(), filetype="pdf")
    assert len(src) == 1
    big = fitz.open()
    for _ in range(50):
        big.insert_pdf(src)
    out = big.tobytes()
    src.close()
    big.close()
    return out


def make_headerless_50_page_pdf() -> bytes:
    """Create a 50-page statement with NO column header words (tests auto-column clustering + balance verification)."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    bal = 50000.00
    for p in range(1, 51):
        c.setFont("Helvetica-Bold", 11)
        c.drawString(40, 800, f"CUSTOM BANK STATEMENT - Page {p} of 50")
        c.setFont("Helvetica", 8.5)
        y = 770
        for r in range(20):
            if r % 5 == 0:
                bal += 2000.00
                db, cr = "0.00", "2,000.00"
            else:
                bal -= 150.00
                db, cr = "150.00", "0.00"
            c.drawString(40, y, "05-11-2026")
            c.drawString(115, y, f"UPI TRANSFER #{p}-{r}")
            c.drawRightString(390, y, db)
            c.drawRightString(465, y, cr)
            c.drawRightString(545, y, f"{bal:,.2f}")
            y -= 28
        c.showPage()
    c.save()
    return buf.getvalue()


def make_bob_style_pdf() -> bytes:
    """Bank of Baroda style PDF: HeadlessChrome/Skia/PDF metadata, white CSS table cells, Sr no, 01 May 2026."""
    buf = io.BytesIO()
    doc_rl = SimpleDocTemplate(buf, pagesize=A4, topMargin=24, bottomMargin=24)
    styles = getSampleStyleSheet()
    data = [["Sr no", "Transaction date", "Value date", "Description", "Cheque number", "Debit", "Credit", "Balance"]]
    bal = 203.72
    rows = [
        ("1", "01 May 2026", "30 Apr 2026", "98890100001035:Int.Pd:01-02-2026 to 30-04-2026", "-", "", "11.00", "192.72 CR"),
        ("2", "06 May 2026", "06 May 2026", "UPI/612672709330/10:54:37/UPI/arjunjaiswal1985@pt", "-", "", "1.00", "193.72 CR"),
        ("3", "06 May 2026", "06 May 2026", "UPI/205539552358/16:07:47/UPI/arjunjaiswal1985@pt", "-", "", "1.00", "194.72 CR"),
        ("4", "06 May 2026", "06 May 2026", "Dep-NEFT-HDFCH00978937862-SVKM S D J SANGHVI", "-", "", "1,11,898.00", "1,12,092.72 CR"),
        ("5", "06 May 2026", "06 May 2026", "UPI/604061625746/17:57:40/UPI/ampirefinance.payu@", "-", "41,920.00", "", "70,172.72 CR"),
    ]
    # Note: row 1 printed balance 192.72 matches opening 181.72 + 11.00; rows 2..5 match 100%
    data.extend(rows)
    # Add 12 more rows so white cell backgrounds exceed 10/page (like real Skia/PDF CSS tables)
    bal = 70172.72
    for idx in range(6, 18):
        bal -= 100.00
        data.append([str(idx), "07 May 2026", "07 May 2026", f"UPI/6040616{idx:05d}/MERCHANT", "-", "100.00", "", f"{bal:,.2f} CR"])

    t = Table(data, colWidths=[28, 60, 58, 165, 45, 52, 55, 65])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("FONTSIZE", (0, 0), (-1, -1), 6.5),
        ("FONTNAME", (-1, -1), (-1, -1), "Helvetica-Bold"),  # Bold last balance (same font family!)
    ]))
    doc_rl.build([
        Paragraph("Account statement from 01 - 05 - 2026 to 19 - 11 - 2026", styles["Normal"]),
        t,
        Paragraph("Account Details - Account holder name: ARJUN KRISHNAKUMAR JAISWAL", styles["Normal"]),
    ])
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    doc.set_metadata({
        "creator": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/156.0.0.0 Safari/537.36",
        "producer": "Skia/PDF m156",
    })
    out = doc.tobytes()
    doc.close()
    return out


def make_mixed_pdf() -> bytes:
    """1 digital text page + 1 pure scanned image page."""
    doc = fitz.open(stream=make_authentic_pdf(1), filetype="pdf")
    img = Image.new("RGB", (600, 800), color=(245, 245, 245))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(fitz.Rect(20, 20, 575, 822), stream=img_buf.getvalue())
    out = doc.tobytes()
    doc.close()
    return out


def make_tampered_pdf(auth_bytes: bytes) -> bytes:
    doc = fitz.open(stream=auth_bytes, filetype="pdf")
    page = doc[0]
    page.draw_rect(fitz.Rect(370, 155, 540, 178), color=(1, 1, 1), fill=(1, 1, 1))
    page.insert_text((390, 170), "185000.00   234550.00", fontname="times-roman", fontsize=10, color=(0, 0, 0))
    doc.set_metadata(
        {
            "creator": "iLovePDF Editor",
            "producer": "Canva PDF Modifier",
            "creationDate": "D:20261016100000",
            "modDate": "D:20261020183000",
        }
    )
    out = doc.tobytes()
    doc.close()
    return out


def run_tests():
    import asyncio

    client = TestClient(app)

    # 1. Health & sample & UI
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Ask PDF (RAG)" in r_index.text

    health = client.get("/api/health").json()
    assert health["openai_configured"] is True
    assert health["default_model"] == "gpt-4o-mini"

    r_sample = client.get("/api/sample")
    assert r_sample.status_code == 200

    # 2. 53-Page Union Bank Fast Table + 1-Call Extraction Benchmark
    ub_pdf = make_union_bank_53_page_pdf()
    t0 = time.perf_counter()
    f_ub = analyze_pdf_forensics(ub_pdf)
    inspected_ub = inspect_pdf_pages(ub_pdf)
    dig_nums = [p["page_number"] for p in inspected_ub if p["mode"] == "digital_text"]
    ban_nums = [p["page_number"] for p in inspected_ub if p["mode"] == "skip_banner"]
    scan_nums = [p["page_number"] for p in inspected_ub if p["mode"] == "scanned_ocr"]
    assert len(dig_nums) == 52
    assert ban_nums == [53]
    assert scan_nums == []

    tables = extract_digital_statement_tables(ub_pdf, dig_nums)
    t1 = time.perf_counter()
    assert tables is not None
    total_rows = sum(len(v) for v in tables.values())
    assert total_rows == 52 * 25, f"Expected 1300 rows, got {total_rows}"
    assert (t1 - t0) < 5.0, f"53-page local forensics+table parse took too long: {t1-t0:.2f}s"
    print(f"53-page Union Bank local forensics + 1,300-row table extraction: {t1-t0:.2f}s")

    # Verify fast_digital_table mode makes ONLY 1 API call for 53 pages + SHA-256 cache hit = 0 calls
    sha_ub = hashlib.sha256(ub_pdf).hexdigest()
    cfile_ub = CACHE_DIR / f"ocr_v3_{sha_ub}_gpt-4o-mini.json"
    if cfile_ub.exists():
        cfile_ub.unlink()

    fake_hdr = {
        "document_type": "BANK_STATEMENT",
        "header": {
            "bank_name": "Union Bank of India",
            "bank_code": "UBIN",
            "ifsc": "UBIN0908665",
            "account_number_masked": "520331002496342",
            "account_type": "SAVINGS",
            "currency": "INR",
            "period_start": "2026-09-03",
            "period_end": "2026-12-03",
        },
        "general_document_data": {"title": None, "summary": None, "key_fields": {}},
    }
    mock_hdr_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(fake_hdr)))],
        usage=SimpleNamespace(prompt_tokens=600, completion_tokens=150),
    )

    with patch("app.ocr_extractor.AsyncOpenAI") as mock_cls:
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(return_value=mock_hdr_resp)
        mock_cls.return_value = inst

        res1 = asyncio.run(extract_pdf_with_openai_ocr(ub_pdf, api_key="sk-test", model="gpt-4o-mini", use_cache=True))
        assert res1["api_calls_made"] == 1, f"Expected 1 API call for 53-page fast table, got {res1['api_calls_made']}"
        assert res1["extraction_mode"] == "fast_digital_table"
        assert res1["skipped_banner_pages_count"] == 1

        rep_ub = build_analysis_report(res1, f_ub, "union_53.pdf")
        assert len(rep_ub["transactions"]) == 1300

        res2 = asyncio.run(extract_pdf_with_openai_ocr(ub_pdf, api_key="sk-test", model="gpt-4o-mini", use_cache=True))
        assert res2["cache_hit"] is True
        assert res2["api_calls_made"] == 0

    if cfile_ub.exists():
        cfile_ub.unlink()

    # 3. HDFC/SBI 50-page layout + Headerless 50-page auto-clustered layout
    hdfc_50 = make_hdfc_style_50_page_pdf()
    t_h0 = time.perf_counter()
    h_tables = extract_digital_statement_tables(hdfc_50, list(range(1, 51)))
    t_h1 = time.perf_counter()
    assert h_tables is not None and sum(len(v) for v in h_tables.values()) == 1000
    assert (t_h1 - t_h0) < 2.0, f"HDFC 50-page table parse slow: {t_h1-t_h0:.2f}s"
    print(f"50-page HDFC/SBI-style 1,000-row table extraction: {t_h1-t_h0:.2f}s")

    hdrless_50 = make_headerless_50_page_pdf()
    t_l0 = time.perf_counter()
    l_tables = extract_digital_statement_tables(hdrless_50, list(range(1, 51)))
    t_l1 = time.perf_counter()
    assert l_tables is not None and sum(len(v) for v in l_tables.values()) == 1000
    assert (t_l1 - t_l0) < 2.0, f"Headerless 50-page table parse slow: {t_l1-t_l0:.2f}s"
    print(f"50-page Headerless auto-clustered 1,000-row extraction: {t_l1-t_l0:.2f}s")

    # Clean Bank of Baroda style PDF (Skia/PDF, white CSS cells, bold closing balance)
    bob_pdf = make_bob_style_pdf()
    f_bob = analyze_pdf_forensics(bob_pdf)
    assert f_bob["verdict"] == "AUTHENTIC", f"False positive on clean Skia/PDF BOB statement: {f_bob}"
    assert f_bob["risk_score"] == 0, f"Expected 0 risk score on clean BOB PDF, got {f_bob}"
    bob_tables = extract_digital_statement_tables(bob_pdf, [1])
    assert bob_tables is not None and len(bob_tables[1]) == 17, f"Expected 17 BOB rows, got {bob_tables}"

    # Clean PDFium bank PDF must be AUTHENTIC (risk_score == 0)
    d_pdfium = fitz.open(stream=make_authentic_pdf(1), filetype="pdf")
    d_pdfium.set_metadata({"creator": "PDFium", "producer": "PDFium"})
    pdfium_bytes = d_pdfium.tobytes()
    d_pdfium.close()
    f_pdfium = analyze_pdf_forensics(pdfium_bytes)
    assert f_pdfium["verdict"] == "AUTHENTIC" and f_pdfium["risk_score"] == 0, f"PDFium false positive: {f_pdfium}"

    # Bandhan Bank style PDF (Oct31, 2026 | INR2,00,995.98 | Dr / Cr | Helvetica + ArialMT)
    buf_bd = io.BytesIO()
    doc_bd = SimpleDocTemplate(buf_bd, pagesize=A4, topMargin=24, bottomMargin=24)
    st_bd = getSampleStyleSheet()
    bd_rows = [["Transaction Date", "Value Date", "Description", "Amount", "Dr / Cr", "Balance"]]
    bd_bal = 3633.98
    for i in range(6):
        if i % 2 == 0:
            bd_bal += 200995.98
            bd_rows.append(["Oct31, 2026", "Oct31, 2026", "NEFT CR-SALARY", "INR2,00,995.98", "Cr", f"INR{bd_bal:,.2f}"])
        else:
            bd_bal -= 2500.00
            bd_rows.append(["Oct26, 2026", "Oct26, 2026", "UPI/DR/MERCHANT", "INR2,500.00", "Dr", f"INR{bd_bal:,.2f}"])
    t_bd = Table(bd_rows, colWidths=[65, 65, 160, 75, 45, 80])
    t_bd.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 7)]))
    doc_bd.build([Paragraph("Bandhan Bank - Current and Savings Account Statement - IFSC: BDBL0001872", st_bd["Normal"]), t_bd])
    bd_tables = extract_digital_statement_tables(buf_bd.getvalue(), [1])
    assert bd_tables is not None and len(bd_tables[1]) == 6, f"Bandhan Bank table parse failed: {bd_tables}"
    assert analyze_pdf_forensics(buf_bd.getvalue())["verdict"] == "AUTHENTIC"

    # 5. Mixed digital + scanned page detection
    mixed_pdf = make_mixed_pdf()
    inspected_mix = inspect_pdf_pages(mixed_pdf)
    assert inspected_mix[0]["mode"] == "digital_text"
    assert inspected_mix[1]["mode"] == "scanned_ocr"

    # 4. Forensics authentic vs tampered
    auth_pdf = make_authentic_pdf(1)
    assert analyze_pdf_forensics(auth_pdf)["verdict"] == "AUTHENTIC"
    tamp_pdf = make_tampered_pdf(auth_pdf)
    f_tamp = analyze_pdf_forensics(tamp_pdf)
    assert f_tamp["verdict"] == "LIKELY_EDITED"
    assert "NUMERIC_FONT_INCONSISTENCY" in {f["code"] for f in f_tamp["findings"]}

    # 5. Full /api/analyze + /api/ask RAG pipeline
    mock_auth_ocr = {
        "model_used": "gpt-4o-mini",
        "page_count": 1,
        "digital_pages_count": 1,
        "scanned_pages_count": 0,
        "api_calls_made": 1,
        "cache_hit": False,
        "extraction_mode": "hybrid_batched_text",
        "token_usage": {"prompt_tokens": 350, "completion_tokens": 210, "total_tokens": 560},
        "pages": [
            {
                "document_type": "BANK_STATEMENT",
                "page_number": 1,
                "extraction_mode": "digital_text",
                "raw_text": "HDFC BANK LTD RAHUL SHARMA Opening Balance 50000.00 Salary 85000.00 Rent 22000.00 Closing 105500.00",
                "header": {
                    "bank_name": "HDFC Bank Ltd",
                    "bank_code": "HDFC",
                    "ifsc": "HDFC0000240",
                    "branch": "Indiranagar, Bengaluru",
                    "account_holder_name": "RAHUL SHARMA",
                    "account_number_masked": "XXXXXX4821",
                    "account_type": "SAVINGS",
                    "currency": "INR",
                    "period_start": "2026-10-01",
                    "period_end": "2026-10-15",
                    "printed_opening_balance": "50000.00",
                    "printed_closing_balance": "105500.00",
                    "printed_total_debits": "29500.00",
                    "printed_total_credits": "85000.00",
                },
                "transactions": [
                    {"date": "2026-10-02", "narration": "UPI/SWIGGY FOOD ORDER", "transaction_type": "DEBIT", "debit": "450.00", "credit": "0.00", "balance": "49550.00", "channel": "UPI", "counterparty": "SWIGGY"},
                    {"date": "2026-10-05", "narration": "NEFT/SALARY ACME CORP LTD", "transaction_type": "CREDIT", "debit": "0.00", "credit": "85000.00", "balance": "134550.00", "channel": "NEFT", "counterparty": "ACME CORP LTD"},
                    {"date": "2026-10-08", "narration": "UPI/RENT LANDLORD", "transaction_type": "DEBIT", "debit": "22000.00", "credit": "0.00", "balance": "112550.00", "channel": "UPI", "counterparty": "LANDLORD"},
                    {"date": "2026-10-12", "narration": "ATM CASH WDL BANGALORE", "transaction_type": "DEBIT", "debit": "5000.00", "credit": "0.00", "balance": "107550.00", "channel": "ATM", "counterparty": "ATM"},
                    {"date": "2026-10-13", "narration": "UPI/BLINKIT GROCERY", "transaction_type": "DEBIT", "debit": "1200.00", "credit": "0.00", "balance": "106350.00", "channel": "UPI", "counterparty": "BLINKIT"},
                    {"date": "2026-10-14", "narration": "UPI/UBER RIDE", "transaction_type": "DEBIT", "debit": "350.00", "credit": "0.00", "balance": "106000.00", "channel": "UPI", "counterparty": "UBER"},
                    {"date": "2026-10-15", "narration": "UPI/ZOMATO ORDER", "transaction_type": "DEBIT", "debit": "500.00", "credit": "0.00", "balance": "105500.00", "channel": "UPI", "counterparty": "ZOMATO"},
                ],
                "visual_forensics": {"is_visually_suspicious": False, "visual_risk_score": 0, "observations": ["Clean"]},
            }
        ],
    }

    with patch("app.main.extract_pdf_with_openai_ocr", new=AsyncMock(return_value=mock_auth_ocr)):
        r_ok = client.post("/api/analyze", files={"file": ("authentic.pdf", auth_pdf, "application/pdf")})
        assert r_ok.status_code == 200
        rep = r_ok.json()
        assert rep["metadata"]["api_calls_made"] == 1
        assert rep["metadata"]["rag_chunks_indexed"] >= 4

        # Strict schema parity check against BSA-20261204-8BC4821567.json
        ref = r_sample.json()
        dynamic_dicts = {"events_by_month", "row_segmentation", "category_basis_counts", "transaction_flags"}
        for sec in ref.keys():
            if sec == "tampering_analysis":
                continue
            assert sec in rep, f"Missing top-level section: {sec}"
            if isinstance(ref[sec], dict) and isinstance(rep[sec], dict):
                missing = set(ref[sec].keys()) - set(rep[sec].keys())
                assert not missing, f"Section {sec} missing keys: {missing}"
                for k in ref[sec].keys():
                    if k not in dynamic_dicts and isinstance(ref[sec][k], dict) and isinstance(rep[sec][k], dict):
                        sub_m = set(ref[sec][k].keys()) - set(rep[sec][k].keys())
                        assert not sub_m, f"Section {sec}.{k} missing keys: {sub_m}"
        assert "estimated_monthly_income" in rep["income"]
        assert "months" in rep["income"]["salary_like"] and "monthly_median" in rep["income"]["salary_like"]

        # Test /api/v1/analyze-base64 & optional ANALYZER_API_KEY auth
        import base64, os
        b64_pdf = base64.b64encode(auth_pdf).decode("ascii")
        r_b64 = client.post("/api/v1/analyze-base64", json={"filename": "mobile_upload.pdf", "pdf_base64": b64_pdf})
        assert r_b64.status_code == 200
        assert r_b64.json()["metadata"]["filename"] == "mobile_upload.pdf"

        os.environ["ANALYZER_API_KEY"] = "secret-device-key-123"
        try:
            r_unauth = client.post("/api/v1/analyze-base64", json={"filename": "mobile_upload.pdf", "pdf_base64": b64_pdf})
            assert r_unauth.status_code == 401
            r_auth = client.post(
                "/api/v1/analyze-base64",
                headers={"X-API-Key": "secret-device-key-123"},
                json={"filename": "mobile_upload.pdf", "pdf_base64": b64_pdf},
            )
            assert r_auth.status_code == 200
        finally:
            os.environ.pop("ANALYZER_API_KEY", None)

        # Test password-protected PDF (missing -> 422, wrong -> 422, correct -> 200 AUTHENTIC)
        enc_doc = fitz.open(stream=auth_pdf, filetype="pdf")
        enc_pdf = enc_doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="MyBank@123", owner_pw="Owner@123")
        enc_doc.close()

        r_no_pw = client.post("/api/analyze", files={"file": ("locked.pdf", enc_pdf, "application/pdf")})
        assert r_no_pw.status_code == 422 and r_no_pw.json()["error_code"] == "PDF_PASSWORD_REQUIRED"

        r_bad_pw = client.post("/api/analyze", files={"file": ("locked.pdf", enc_pdf, "application/pdf")}, data={"password": "wrong"})
        assert r_bad_pw.status_code == 422 and r_bad_pw.json()["error_code"] == "INVALID_PDF_PASSWORD"

        r_ok_pw = client.post("/api/analyze", files={"file": ("locked.pdf", enc_pdf, "application/pdf")}, data={"password": "MyBank@123"})
        assert r_ok_pw.status_code == 200
        assert r_ok_pw.json()["metadata"]["was_password_protected"] is True
        assert r_ok_pw.json()["tampering_analysis"]["verdict"] == "AUTHENTIC"

    # Test non-bank-statement PDF rejection (must return 400 "Please upload a valid bank statement PDF.")
    non_bank_doc = fitz.open()
    p_nb = non_bank_doc.new_page()
    p_nb.insert_text((50, 100), "Software Engineer Resume - Skills: Python, React, FastAPI, Docker, Kubernetes, PostgreSQL, AWS, Git, CI/CD, Testing, Agile Development and Cloud Architecture.")
    non_bank_pdf = non_bank_doc.tobytes()
    non_bank_doc.close()
    r_non_bank = client.post("/api/analyze", files={"file": ("resume.pdf", non_bank_pdf, "application/pdf")})
    assert r_non_bank.status_code == 400
    assert "valid bank statement" in r_non_bank.json()["detail"].lower()

    r_non_pdf = client.post("/api/analyze", files={"file": ("notes.txt", b"hello world", "text/plain")})
    assert r_non_pdf.status_code == 400

    chunks = build_chunks_from_report(rep, mock_auth_ocr)
    hits = _bm25_retrieve("How much was paid for rent?", chunks, top_k=3)
    assert len(hits) >= 1

    rag_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Rent payment was ₹22,000.00 on 2026-10-08 [Page 1]."))],
        usage=SimpleNamespace(prompt_tokens=180, completion_tokens=25, total_tokens=205),
    )
    with patch("app.rag.AsyncOpenAI") as mock_rag_cls:
        rag_inst = MagicMock()
        rag_inst.embeddings.create = AsyncMock(side_effect=RuntimeError("skip embeddings in unit test"))
        rag_inst.chat.completions.create = AsyncMock(return_value=rag_resp)
        mock_rag_cls.return_value = rag_inst

        r_ask = client.post(
            "/api/ask",
            json={
                "source_sha256": rep["source_sha256"],
                "question": "How much was paid for rent?",
                "report": rep,
            },
        )
        assert r_ask.status_code == 200
        ans = r_ask.json()
        assert "22,000.00" in ans["answer"]
        assert ans["retrieval_method"] == "bm25_local_fallback"

    # Dedicated Lending Rules Tests: Bounces, UPIOR, ACHInwDr multi-loan EMI, MClick Gateways, Salary Intelligence, ABB
    from app.lending_rules import classify_return_event, parse_narration_details

    ret_cases = [
        ("CHGS-ACHRet-030626-Amt7100-RN-11160-RAZORPAY", "DEBIT", "ACH_RETURN_CHARGE", True, "7100.00"),
        ("ACH RETURN 998877", "DEBIT", "ACH_RETURN_INDICATOR", True, None),
        ("NACH RET HDFC BANK", "DEBIT", "NACH_RETURN_INDICATOR", True, None),
        ("ECS RETURN CHARGES", "DEBIT", "ECS_RETURN_INDICATOR", True, None),
        ("CHQ RET INWARD 4455", "DEBIT", "CHEQUE_RETURN_INDICATOR", True, "5000.00"),
        ("MANDATE FAIL BAJAJ", "DEBIT", "MANDATE_FAILURE", True, None),
        ("INSUFFICIENT FUNDS", "DEBIT", "POSSIBLE_PAYMENT_FAILURE", True, None),
        ("UPIOR/123456789/merchant@ybl", "CREDIT", "UPI_REVERSAL", False, None),
    ]
    for nar, ttype, exp_cls, exp_bounce, exp_amt in ret_cases:
        res = classify_return_event({"narration": nar, "transaction_type": ttype, "debit": "5000.00", "credit": "5000.00"})
        assert res is not None and res["classification"] == exp_cls, f"Failed classify_return_event for {nar}: {res}"
        assert res["is_confirmed_bounce"] is exp_bounce
        if exp_amt:
            assert res["returned_amount"] == exp_amt

    mclick_nd = parse_narration_details("Paynetz:MClick:987654:Merchant")
    assert mclick_nd["is_mclick"] is True and mclick_nd["payment_gateway"] == "Paynetz (MClick)"
    upi_nd = parse_narration_details("UPI:55667788:rahul@okaxis(RAHUL SHARMA)")
    assert upi_nd["channel"] == "UPI" and upi_nd["counterparty"] == "RAHUL SHARMA"

    lending_mock_ocr = {
        "extraction_mode": "fast_digital_table",
        "model_used": "test",
        "api_calls_made": 0,
        "cache_hit": False,
        "token_usage": {},
        "pages": [
            {
                "page_number": 1,
                "document_type": "BANK_STATEMENT",
                "extraction_mode": "fast_digital_table",
                "header": {
                    "bank_name": "TEST BANK",
                    "account_holder_name": "TEST BORROWER",
                    "period_start": "2026-05-01",
                    "period_end": "2026-07-31",
                },
                "transactions": [
                    {"date": "2026-05-05", "narration": "SALARY MAY 2026", "transaction_type": "CREDIT", "debit": "0.00", "credit": "100000.00", "balance": "120000.00"},
                    {"date": "2026-05-07", "narration": "ACHInwDr-BAJAJ FINANCE LTD/05-2026", "transaction_type": "DEBIT", "debit": "25000.00", "credit": "0.00", "balance": "95000.00"},
                    {"date": "2026-05-10", "narration": "ACHInwDr-BAJAJ FINANCE LTD/05-2026", "transaction_type": "DEBIT", "debit": "1200.00", "credit": "0.00", "balance": "93800.00"},
                    {"date": "2026-05-12", "narration": "MClick/by GATEWAY SETTLEMENT//112233/", "transaction_type": "CREDIT", "debit": "0.00", "credit": "300000.00", "balance": "393800.00"},
                    {"date": "2026-05-14", "narration": "Paynetz:MClick:998877", "transaction_type": "DEBIT", "debit": "295000.00", "credit": "0.00", "balance": "98800.00"},
                    {"date": "2026-05-20", "narration": "CHGS-ACHRet-200526-Amt7100-RN-11160-RAZORPAY", "transaction_type": "DEBIT", "debit": "590.00", "credit": "0.00", "balance": "98210.00"},
                    {"date": "2026-06-05", "narration": "SALARY JUNE 2026", "transaction_type": "CREDIT", "debit": "0.00", "credit": "105000.00", "balance": "203210.00"},
                    {"date": "2026-06-07", "narration": "ACHInwDr-BAJAJ FINANCE LTD/06-2026", "transaction_type": "DEBIT", "debit": "25000.00", "credit": "0.00", "balance": "178210.00"},
                    {"date": "2026-06-10", "narration": "ACHInwDr-BAJAJ FINANCE LTD/06-2026", "transaction_type": "DEBIT", "debit": "1200.00", "credit": "0.00", "balance": "177010.00"},
                    {"date": "2026-06-15", "narration": "IMPS/123456/AMPIRE FINANCE LOAN DISBURSAL", "transaction_type": "CREDIT", "debit": "0.00", "credit": "200000.00", "balance": "377010.00"},
                    {"date": "2026-06-18", "narration": "UPIOR/445566/merchant@okicici", "transaction_type": "CREDIT", "debit": "0.00", "credit": "450.00", "balance": "377460.00"},
                    {"date": "2026-07-05", "narration": "SALARY JULY 2026", "transaction_type": "CREDIT", "debit": "0.00", "credit": "110000.00", "balance": "487460.00"},
                ],
            }
        ],
    }
    lending_rep = build_analysis_report(lending_mock_ocr, f_ub, "lending_rules.pdf")
    assert lending_rep["bounces"]["confirmed_incident_count"] == 1
    assert lending_rep["bounces"]["return_charges_total"] == "590.00"
    assert lending_rep["bounces"]["returned_payment_amount"] == "7100.00"
    assert any(u["classification"] == "UPI_REVERSAL" for u in lending_rep["bounces"]["unclear_events"])
    assert lending_rep["emi"]["active_recurring_loan_count"] == 2
    assert lending_rep["emi"]["estimated_monthly_emi"] == "26200.00"
    assert lending_rep["income"]["estimated_monthly_income"] == "105000.00"
    assert lending_rep["income"]["salary_like"]["count"] == 3
    assert lending_rep["income"]["salary_like"]["last_3_average"] == "105000.00"
    assert lending_rep["balances"]["abb_5_10_15_20_25"] is not None
    assert lending_rep["balances"]["median_daily_balance"] is not None
    assert len(lending_rep["balances"]["monthly_abb_breakdown"]) == 3

    # P0 + P1 + P2 + P3 Multi-Bank Regression Tests (Karnataka Bank, SBI, Union Bank)
    from app.lending_rules import normalize_bank_metadata

    # 1) Karnataka Bank swapped metadata + null unprinted totals + SB Int + monthly opening balance + partial month
    kar_hdr = {
        "bank_name": "REVA GROUP OF EDUCATIONAL INST",
        "bank_code": "KARB0000666",
        "ifsc": "KARNATAKA",
        "period_start": "2026-05-29",
        "period_end": "2026-11-29",
        "printed_opening_balance": "14780.63",
        "printed_closing_balance": "17370.63",
        "printed_total_debits": "0.00",
        "printed_total_credits": "0.00",
        "printed_debit_count": 0,
        "printed_credit_count": 0,
    }
    norm_kar, ev_kar = normalize_bank_metadata(kar_hdr, [])
    assert norm_kar["bank_name"] == "Karnataka Bank"
    assert norm_kar["bank_code"] == "KARB"
    assert norm_kar["ifsc"] == "KARB0000666"
    assert ev_kar["bank_name"]["confidence"] >= 0.95

    kar_ocr = {
        "extraction_mode": "digital_table_fast",
        "model_used": "gpt-4o-mini",
        "api_calls_made": 1,
        "pages": [
            {
                "page_number": 1,
                "document_type": "BANK_STATEMENT",
                "header": kar_hdr,
                "transactions": [
                    {"date": "2026-05-29", "narration": "UPI:111:paytmqr@okicici", "transaction_type": "DEBIT", "debit": "15.00", "credit": "0.00", "balance": "14765.63"},
                    {"date": "2026-05-30", "narration": "SB Int 6662500100640001 From 01-03-26 To 31-05-26", "transaction_type": "CREDIT", "debit": "0.00", "credit": "605.00", "balance": "15370.63"},
                    {"date": "2026-06-05", "narration": "ACHInwDr-CASHFREE PAYMENTS IN/05-06-2026", "transaction_type": "DEBIT", "debit": "1000.00", "credit": "0.00", "balance": "14370.63"},
                    {"date": "2026-06-10", "narration": "SALARY JUNE 2026", "transaction_type": "CREDIT", "debit": "0.00", "credit": "50000.00", "balance": "64370.63"},
                    {"date": "2026-07-05", "narration": "ACHInwDr-CASHFREE PAYMENTS IN/05-07-2026", "transaction_type": "DEBIT", "debit": "1000.00", "credit": "0.00", "balance": "63370.63"},
                    {"date": "2026-07-10", "narration": "SALARY JULY 2026", "transaction_type": "CREDIT", "debit": "0.00", "credit": "50000.00", "balance": "113370.63"},
                ],
            }
        ],
    }
    kar_rep = build_analysis_report(kar_ocr, f_ub, "karnataka.pdf")
    assert kar_rep["schema_version"] == "2.0.0"
    assert kar_rep["metadata"]["bank_name"] == "Karnataka Bank"
    assert kar_rep["metadata"]["bank_code"] == "KARB"
    assert kar_rep["metadata"]["ifsc"] == "KARB0000666"
    assert kar_rep["metadata"]["printed_summary"]["total_debits"] is None
    assert kar_rep["metadata"]["printed_summary"]["total_credits"] is None
    assert kar_rep["metadata"]["printed_summary"]["debit_count"] is None
    assert kar_rep["income"]["interest"]["count"] == 1
    assert kar_rep["monthly"][0]["opening_balance"] == "14780.63"
    assert kar_rep["monthly"][1]["opening_balance"] == kar_rep["monthly"][0]["closing_balance"]
    assert kar_rep["monthly"][0]["partial_month"] is True
    assert kar_rep["monthly"][1]["partial_month"] is False
    assert kar_rep["emi"]["processor_mandate_count"] == 1
    assert kar_rep["emi"]["verified_lender_loan_count"] == 0
    assert len(kar_rep["emi"]["monthly_foir"]) == len(kar_rep["monthly"])

    # 2) SBI leaked account number as printed_opening_balance + UPI/DR ref/counterparty parsing
    sbi_ocr = {
        "extraction_mode": "digital_table_fast",
        "model_used": "gpt-4o-mini",
        "api_calls_made": 1,
        "pages": [
            {
                "page_number": 1,
                "document_type": "BANK_STATEMENT",
                "header": {
                    "bank_name": "State Bank of India",
                    "bank_code": "13235",
                    "ifsc": "SBIN0013235",
                    "period_start": "2026-06-01",
                    "period_end": "2026-06-30",
                    "printed_opening_balance": "20054713736.00",
                    "printed_closing_balance": "46190.41",
                },
                "transactions": [
                    {"date": "2026-06-01", "narration": "01/06/2026 UPI/DR/615246606287/FRIENDS - /UTIB/gpay", "transaction_type": "DEBIT", "debit": "12.00", "credit": "0.00", "balance": "46202.41"},
                    {"date": "2026-06-01", "narration": "01/06/2026 UPI/DR/615251641560/SWIGGY/UTIB/gpay", "transaction_type": "DEBIT", "debit": "12.00", "credit": "0.00", "balance": "46190.41"},
                ],
            }
        ],
    }
    sbi_rep = build_analysis_report(sbi_ocr, f_ub, "sbi.pdf")
    assert sbi_rep["metadata"]["bank_code"] == "SBIN"
    assert sbi_rep["overview"]["opening_balance"] == "46214.41"
    assert sbi_rep["transactions"][0]["reference_number"] == "615246606287"
    assert sbi_rep["transactions"][0]["counterparty"] == "FRIENDS"
    assert sbi_rep["transactions"][1]["merchant_canonical"] == "Swiggy"
    assert "DUPLICATE_LOOKING" not in sbi_rep["transactions"][0]["flags"]

    # 3) Union Bank null bank_name inferred from IFSC UBIN0908665
    ubin_norm, _ = normalize_bank_metadata({"bank_name": None, "bank_code": None, "ifsc": "UBIN0908665"}, [])
    assert ubin_norm["bank_name"] == "Union Bank of India"
    assert ubin_norm["bank_code"] == "UBIN"

    # 4) Pagination + Metrics endpoint checks
    with patch("app.main.extract_pdf_with_openai_ocr", new=AsyncMock(return_value=mock_auth_ocr)):
        r_paged = client.post("/api/v1/analyze?tx_page=1&tx_page_size=2", files={"file": ("paged.pdf", auth_pdf, "application/pdf")})
        assert r_paged.status_code == 200
        pj = r_paged.json()
        assert len(pj["transactions"]) <= 2
        assert pj["transaction_pagination"]["page"] == 1
        rid = pj["report_id"]
        r_txp = client.get(f"/api/v1/reports/{rid}/transactions?page=1&page_size=2")
        assert r_txp.status_code == 200 and r_txp.json()["report_id"] == rid
    r_metrics = client.get("/api/v1/metrics")
    assert r_metrics.status_code == 200 and r_metrics.json()["analyze_requests"] >= 1

    print("ALL FAST-TABLE + HYBRID + RAG + LENDING + P0/P1/P2/P3 TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
