"""
Regression & Synthetic Scanned PDF OCR Pipeline Tests.

Covers:
1. Strict monetary parsing preservation (never scales 35,280.00 -> 35.28).
2. Synthetic skewed raster-image 2-page scanned PDF (no PDF text layer),
   testing OpenCV deskew, empty Withdrawal/Deposit cell preservation,
   headerless Page 2 continuation + Statement Summary, and UPI-AutoPay Rs 1.00
   mandate verification exclusion from active EMIs.
3. Token-budget enforcement and partial report handling.
4. End-to-end HDFC scanned PDF regression (if C:\\Users\\piyus\\Downloads\\hdfc.pdf exists).
"""

import asyncio
import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from app.analyzer import build_analysis_report
from app.forensics import analyze_pdf_forensics
from app.local_ocr import extract_scanned_summary_and_meta, ocr_pdf_pages_local
from app.ocr_extractor import extract_pdf_with_openai_ocr
from app.table_parser import _clean_amount, extract_statement_from_ocr_pages


def _build_synthetic_scanned_pdf(skew_deg: float = -1.4) -> bytes:
    """Create a 2-page raster-only PDF (skewed PNGs embedded in PDF, 0 extractable text)."""
    W, H = 1240, 1754
    font = ImageFont.load_default()
    pages_png = []

    # Page 1
    im1 = Image.new("RGB", (W, H), "white")
    d1 = ImageDraw.Draw(im1)
    d1.text((80, 60), "TEST BANK LTD   IFSC : TEST0000123", fill="black", font=font)
    d1.text((80, 95), "Account No : 123456789012   Statement From : 01/10/2026 To : 30/11/2026", fill="black", font=font)

    # Column Headers
    y_hdr = 220
    d1.text((70, y_hdr), "Date", fill="black", font=font)
    d1.text((240, y_hdr), "Narration", fill="black", font=font)
    d1.text((730, y_hdr), "Withdrawal Amt.", fill="black", font=font)
    d1.text((900, y_hdr), "Deposit Amt.", fill="black", font=font)
    d1.text((1060, y_hdr), "Closing Balance", fill="black", font=font)

    rows_p1 = [
        ("17/10/26", "NEFT CR-ACME TECH PVT LTD-SALARY", "", "120,000.00", "120,000.00"),
        ("18/10/26", "UPI-AUTOPAY-AGF FINLEASE I MANDATE", "1.00", "", "119,999.00"),
        ("20/10/26", "IMPS-RENT TRANSFER", "15,000.00", "", "104,999.00"),
        ("26/11/26", "NEFT CR-AGF FINLEASE INDIA LTD", "", "35,280.00", "140,279.00"),
    ]
    y = 280
    for dt, nar, db, cr, bal in rows_p1:
        d1.text((70, y), dt, fill="black", font=font)
        d1.text((240, y), nar, fill="black", font=font)
        if db:
            d1.text((740, y), db, fill="black", font=font)
        if cr:
            d1.text((910, y), cr, fill="black", font=font)
        d1.text((1065, y), bal, fill="black", font=font)
        y += 55
    pages_png.append(im1)

    # Page 2: Headerless continuation page with 1 transaction + Statement Summary
    im2 = Image.new("RGB", (W, H), "white")
    d2 = ImageDraw.Draw(im2)
    d2.text((80, 60), "TEST BANK LTD   Statement From : 01/10/2026 To : 30/11/2026", fill="black", font=font)
    d2.text((80, 110), "Statement of account", fill="black", font=font)
    # 1 final transaction without repeated table column header
    d2.text((70, 260), "27/11/26", fill="black", font=font)
    d2.text((240, 260), "NEFT DR-VENDOR SETTLEMENT", fill="black", font=font)
    d2.text((740, 260), "35,000.00", fill="black", font=font)
    d2.text((1065, 260), "105,279.00", fill="black", font=font)

    # Statement summary block
    d2.text((80, 390), "STATEMENT SUMMARY :-", fill="black", font=font)
    d2.text((80, 430), "Opening Balance", fill="black", font=font)
    d2.text((260, 430), "Dr Count", fill="black", font=font)
    d2.text((390, 430), "Cr Count", fill="black", font=font)
    d2.text((540, 430), "Debits", fill="black", font=font)
    d2.text((740, 430), "Credits", fill="black", font=font)
    d2.text((940, 430), "Closing Bal", fill="black", font=font)

    d2.text((90, 470), "0.00", fill="black", font=font)
    d2.text((280, 470), "3", fill="black", font=font)
    d2.text((410, 470), "2", fill="black", font=font)
    d2.text((540, 470), "50,001.00", fill="black", font=font)
    d2.text((740, 470), "155,280.00", fill="black", font=font)
    d2.text((940, 470), "105,279.00", fill="black", font=font)
    pages_png.append(im2)

    doc = fitz.open()
    for im in pages_png:
        # Scale up 2x for crisp bitmap text before slight skew
        im_big = im.resize((W * 2, H * 2), Image.Resampling.BICUBIC)
        arr = cv2.cvtColor(np.array(im_big), cv2.COLOR_RGB2BGR)
        if abs(skew_deg) > 0.1:
            h, w = arr.shape[:2]
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), skew_deg, 1.0)
            arr = cv2.warpAffine(arr, mat, (w, h), borderValue=(255, 255, 255))
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=buf.tobytes())
    out = doc.tobytes()
    doc.close()
    return out


class TestScannedOCRPipeline(unittest.TestCase):
    def test_clean_amount_monetary_integrity(self):
        self.assertEqual(_clean_amount("35,280.00"), "35280.00")
        self.assertEqual(_clean_amount("569,000.00"), "569000.00")
        self.assertEqual(_clean_amount("1,381,188.80"), "1381188.80")
        self.assertEqual(_clean_amount("35.280.00"), "35280.00")
        self.assertEqual(_clean_amount("35,280,00"), "35280.00")

    def test_synthetic_skewed_scanned_pdf(self):
        pdf_bytes = _build_synthetic_scanned_pdf(skew_deg=-1.3)
        ocr_pages = ocr_pdf_pages_local(pdf_bytes, use_cache=False)
        self.assertEqual(len(ocr_pages), 2)
        sm = extract_scanned_summary_and_meta(ocr_pages)
        meta = sm["metadata"]
        summary = sm["printed_summary"]
        self.assertEqual(meta["ifsc"], "TEST0000123")
        self.assertEqual(summary["debit_count"], 3)
        self.assertEqual(summary["credit_count"], 2)
        self.assertEqual(summary["total_debits"], "50001.00")
        self.assertEqual(summary["total_credits"], "155280.00")
        self.assertEqual(summary["closing_balance"], "105279.00")

        parsed = extract_statement_from_ocr_pages(
            ocr_pages,
            period_start=meta.get("period_start"),
            period_end=meta.get("period_end"),
        )
        self.assertIsNotNone(parsed)
        txs = [tx for p in sorted(parsed["txs_by_page"]) for tx in parsed["txs_by_page"][p]]
        self.assertEqual(len(txs), 5)
        self.assertEqual(parsed["layout_meta"]["balance_links_consistent"], 4)
        self.assertEqual(txs[3]["transaction_type"], "CREDIT")
        self.assertEqual(txs[3]["credit"], "35280.00")
        self.assertEqual(txs[4]["debit"], "35000.00")
        self.assertEqual(txs[4]["balance"], "105279.00")

        # Run full analyzer and verify UPI-AutoPay Rs 1.00 is not an active EMI
        ocr_res = {
            "extractor_version": "v2_localocr",
            "model_used": "local_ocr_only",
            "page_count": 2,
            "api_calls_made": 0,
            "extraction_mode": "local_ocr_first",
            "pages": [
                {
                    "document_type": "BANK_STATEMENT",
                    "page_number": p.page_no,
                    "extraction_mode": "local_ocr_table",
                    "raw_text": " ".join(w[4] for w in p.words),
                    "header": {
                        "bank_name": meta.get("bank_name"),
                        "ifsc": meta.get("ifsc"),
                        "statement_period_start": meta.get("period_start"),
                        "statement_period_end": meta.get("period_end"),
                        "printed_opening_balance": summary.get("opening_balance"),
                        "printed_closing_balance": summary.get("closing_balance"),
                        "printed_total_debits": summary.get("total_debits"),
                        "printed_total_credits": summary.get("total_credits"),
                        "printed_debit_count": summary.get("debit_count"),
                        "printed_credit_count": summary.get("credit_count"),
                    } if idx == 0 else {},
                    "transactions": parsed["txs_by_page"].get(p.page_no, []),
                    "visual_forensics": {"is_visually_suspicious": False, "visual_risk_score": 0, "observations": []},
                }
                for idx, p in enumerate(ocr_pages)
            ],
            "token_usage": {"total_tokens": 0, "estimated_cost_usd": 0.0, "token_budget": 120000},
        }
        forensics = analyze_pdf_forensics(pdf_bytes)
        report = build_analysis_report(ocr_res, forensics, "synthetic_scan.pdf")
        self.assertEqual(report["validation"]["status"], "VERIFIED")
        self.assertEqual(report["validation"]["completeness"], "FULL")
        self.assertEqual(report["emi"]["active_recurring_loan_count"], 0)
        self.assertGreaterEqual(report["mandate_analysis"]["mandate_registration_count"], 1)

    def test_token_budget_blocks_excess_vision_fallback(self):
        # Create blank image PDF where local OCR finds no table columns
        doc = fitz.open()
        img = np.full((600, 500, 3), 255, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=buf.tobytes())
        pdf_bytes = doc.tobytes()
        doc.close()

        res = asyncio.run(
            extract_pdf_with_openai_ocr(
                pdf_bytes,
                api_key="sk-dummy-test-key",
                use_cache=False,
                token_budget=100,  # smaller than single Vision batch reserve (2500)
            )
        )
        self.assertTrue(res["budget_exhausted"])
        self.assertEqual(res["api_calls_made"], 0)
        self.assertEqual(res["token_usage"]["total_tokens"], 0)

    def test_hdfc_real_scanned_pdf_regression(self):
        hdfc_path = Path(r"C:\Users\piyus\Downloads\hdfc.pdf")
        if not hdfc_path.exists():
            self.skipTest("HDFC regression PDF not present on disk")
        pdf_bytes = hdfc_path.read_bytes()

        ocr_res = asyncio.run(
            extract_pdf_with_openai_ocr(
                pdf_bytes,
                api_key=None,
                use_cache=True,
                token_budget=120000,
            )
        )
        self.assertEqual(ocr_res["page_count"], 7)
        self.assertEqual(ocr_res["api_calls_made"], 0)
        self.assertEqual(ocr_res["token_usage"]["total_tokens"], 0)
        self.assertFalse(ocr_res["budget_exhausted"])

        forensics = analyze_pdf_forensics(pdf_bytes)
        report = build_analysis_report(ocr_res, forensics, "hdfc.pdf")

        # Section 11 exact regression checks
        self.assertEqual(report["metadata"]["bank_name"], "HDFC BANK")
        self.assertEqual(report["metadata"]["ifsc"], "HDFC0000592")
        self.assertEqual(report["metadata"]["statement_period_start"], "2026-10-01")
        self.assertEqual(report["metadata"]["statement_period_end"], "2026-11-26")

        txs = report["transactions"]
        self.assertEqual(len(txs), 82)
        self.assertEqual(report["expenses"]["debit_count"], 65)
        self.assertEqual(report["income"]["credit_count"], 17)
        self.assertEqual(report["summary"]["opening_balance"], "0.00")
        self.assertEqual(report["summary"]["closing_balance"], "1214.20")
        self.assertEqual(report["summary"]["total_credits"], "1382403.00")
        self.assertEqual(report["summary"]["total_debits"], "1381188.80")
        self.assertEqual(report["summary"]["net_cash_flow"], "1214.20")

        self.assertEqual(report["validation"]["status"], "VERIFIED")
        self.assertEqual(report["validation"]["balance_chain_breaks"], 0)
        self.assertEqual(report["validation"]["completeness"], "FULL")
        self.assertFalse(any(t["date"].startswith("2022") for t in txs))

        # Key ground-truth transactions preserved
        self.assertTrue(any(t["date"] == "2026-10-30" and t["credit"] == "370527.00" for t in txs))
        self.assertTrue(any(t["date"] == "2026-11-26" and t["credit"] == "35280.00" for t in txs))
        self.assertEqual(txs[-1]["source_page"], 7)
        self.assertEqual(txs[-1]["date"], "2026-11-26")
        self.assertEqual(txs[-1]["debit"], "35000.00")
        self.assertEqual(txs[-1]["balance"], "1214.20")

        # Tampering separation & mandate protection
        self.assertEqual(report["tampering_analysis"]["verdict"], "AUTHENTIC")
        self.assertEqual(report["tampering_analysis"]["evidence_verdict"], "NO_TAMPERING_INDICATORS_DETECTED")
        self.assertGreaterEqual(report["mandate_analysis"]["mandate_registration_count"], 1)
        # Ensure Rs 1.00 UPI-AUTOPAY is NOT promoted as confirmed recurring EMI
        for obl in report["emi"]["recurring_obligations"]:
            self.assertGreater(float(obl["estimated_monthly_amount"]), 5.0)


if __name__ == "__main__":
    unittest.main()
