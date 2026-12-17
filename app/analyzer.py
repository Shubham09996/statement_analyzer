"""
Standardized Bank Statement Reconciliation, Credit Underwriting & FCU Forensics Builder.

Produces a unified JSON schema across all banks (SBI, HDFC, Union Bank, Standard Chartered, etc.)
serving both the FCU panel (tampering detection & balance chain validation) and the Credit panel
(income estimation, stability, recurring credits, EMI/FOIR, bounces, pass-through/round-trip cashflow).
"""

from __future__ import annotations

import calendar
import re
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

from app.layout_mapper import extract_printed_summary_from_text
from app.lending_rules import (
    analyze_average_bank_balance,
    analyze_salary_intelligence,
    classify_lender_or_processor,
    classify_return_event,
    detect_payment_gateway,
    normalize_bank_metadata,
    normalize_merchant_name,
    parse_narration_details,
    repair_structural_transaction_artifacts,
)

SCHEMA_VERSION = "2.0.0"
RULES_VERSION = "2026.12.1"


ZERO = Decimal("0.00")
TOLERANCE = Decimal("0.02")

CATEGORY_LABELS = {
    "UPI_TRANSFER": "UPI transfer to individuals",
    "NEFT_TRANSFER": "NEFT bank transfer",
    "IMPS_TRANSFER": "IMPS bank transfer",
    "RTGS_TRANSFER": "RTGS bank transfer",
    "FOOD_DINING": "Food & dining",
    "GROCERIES": "Groceries & supermarkets",
    "SHOPPING": "Shopping & e-commerce",
    "UTILITIES": "Utilities & bills",
    "RENT": "Rent & housing",
    "TRAVEL": "Travel & transport",
    "FUEL": "Fuel & auto",
    "MEDICAL": "Healthcare & pharmacy",
    "SELF_TRANSFER": "Self transfer",
    "EMI_LOAN": "Loan / EMI repayment",
    "CREDIT_CARD": "Credit card bill",
    "BANK_CHARGES": "Bank fees & return charges",
    "PAYMENT_GATEWAY": "Payment gateway / MClick",
    "CASH_WITHDRAWAL": "ATM / Cash withdrawal",
    "CASH_DEPOSIT": "Cash deposit",
    "SALARY": "Salary / payroll",
    "LOAN_DISBURSAL": "Loan disbursal",
    "REFUND_REVERSAL": "Refund / reversal",
    "INTEREST": "Bank interest",
    "INVESTMENT": "Investments & mutual funds",
    "PENSION": "Pension",
    "OTHER": "Other / uncategorized",
}

LOAN_KEYWORDS = (
    "FINCAP", "FINLEASE", "FINCORP", "FINANCE", "LOAN", "CRED", "CAPITAL",
    "LENDING", "MUTHOOT", "BAJAJ", "FIBE", "RUPEEK", "CASHE", "KREDIT",
    "NAVI", "PAYU FIN", "MONEY", "FINSERV", "CREDITSEA", "ZEST", "KISSHT",
    "DHANI", "INSTAMON", "LENDEN", "PAISABOX", "FLEXI", "SALARY",
)


def _d(val: Any, default: Optional[Decimal] = ZERO) -> Optional[Decimal]:
    """Safely parse monetary string/number into Decimal quantized to 2 places."""
    if val is None or val == "":
        return default
    if isinstance(val, Decimal):
        return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    s = str(val).strip()
    s = re.sub(r"[₹$€£,\s]", "", s)
    is_neg = False
    if s.lower().endswith("dr"):
        s = s[:-2].strip()
        is_neg = True
    elif s.lower().endswith("cr"):
        s = s[:-2].strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
        is_neg = True
    try:
        dec = Decimal(s)
        if is_neg and dec > 0:
            dec = -dec
        return dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError):
        return default


def _fmt(val: Optional[Decimal]) -> Optional[str]:
    if val is None:
        return None
    return f"{val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"


def _pct_str(part: Decimal, whole: Decimal) -> str:
    if whole <= ZERO:
        return "0.00"
    return f"{(part / whole * Decimal('100')):.2f}"


def _parse_iso_date(val: Optional[str]) -> Optional[date]:
    if not val:
        return None
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d-%b-%Y", "%d %b %Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s[:11], fmt).date()
        except ValueError:
            continue
    return None


def _cv_pct(values: List[float]) -> str:
    if len(values) < 2:
        return "0.00"
    mean = statistics.mean(values)
    if abs(mean) < 1e-9:
        return "0.00"
    stdev = statistics.pstdev(values)
    return f"{(stdev / abs(mean) * 100.0):.2f}"


def _categorize_transaction(tx: Dict[str, Any], account_holder: Optional[str]) -> Tuple[str, float, str, str]:
    """Deterministic narration & channel categorization for credits and debits."""
    nar = (tx.get("narration") or "").upper()
    cp = (tx.get("counterparty") or "").upper()
    channel = (tx.get("channel") or "OTHER").upper()
    tx_type = tx.get("transaction_type", "DEBIT")

    # 1. Dedicated return / bounce classification takes precedence over merchant names
    # (e.g. CHGS-ACHRet-...-RAZORPAY must classify as BANK_CHARGES, not EMI_LOAN).
    ret_info = classify_return_event(tx)
    if ret_info:
        if ret_info["classification"] == "UPI_REVERSAL":
            return "REFUND_REVERSAL", 0.9, "narration:upi_reversal", "NARRATION_RULE"
        if tx_type == "DEBIT":
            return "BANK_CHARGES", 0.95, f"narration:{ret_info['classification'].lower()}", "NARRATION_RULE"
        return "REFUND_REVERSAL", 0.92, f"narration:{ret_info['classification'].lower()}", "NARRATION_RULE"

    if account_holder:
        ah_tokens = [t for t in re.split(r"\s+", account_holder.upper()) if len(t) >= 3 and t not in ("MR", "MS", "MRS", "SHRI", "SMT")]
        if ah_tokens and (
            all(t in nar for t in ah_tokens[:2])
            or (cp and all(t in cp for t in ah_tokens[:2]))
            or ("SELF" in nar)
        ):
            return "SELF_TRANSFER", 0.9, "narration:account_holder_match", "SELF_TRANSFER_MATCH"

    if any(k in nar for k in ("OWN ACCOUNT", "TRF TO SELF", "TRANSFER FROM UBI AC")):
        return "SELF_TRANSFER", 0.85, "narration:self_keyword", "NARRATION_RULE"

    if any(k in nar for k in ("RTNCHG", "RETURN CHG", "BOUNCE", "CHQ RET", "NACH RET", "ECS RET", "PENAL", "INSUFFICIENT", "MIN BAL", "EMANCH/")):
        return "BANK_CHARGES", 0.92, "narration:charge_return", "NARRATION_RULE"

    gateway_name = detect_payment_gateway(nar)

    if tx_type == "CREDIT":
        if any(k in nar for k in ("REFUND", "REVERSAL", "/REV/", "NDPS REFUND", "CASHBACK", "UPIOR/")):
            return "REFUND_REVERSAL", 0.9, "narration:refund", "NARRATION_RULE"
        if any(k in nar for k in ("INT.PD", "INTEREST PAID", "INT PD", "SB INTEREST", "SB INT", "CREDIT INTEREST", "INT. CAP", "INTEREST CREDIT")):
            return "INTEREST", 0.95, "narration:interest", "NARRATION_RULE"
        if "PENSION" in nar:
            return "PENSION", 0.9, "narration:pension", "NARRATION_RULE"
        if any(k in nar for k in ("BY CASH", "CASH DEP", "CDM ", "CASH DEPOSIT")):
            return "CASH_DEPOSIT", 0.92, "narration:cash_deposit", "NARRATION_RULE"
        if (
            any(k in nar for k in ("SALARY", "PAYROLL", "STIPEND", "PAYSLIP", "REMUNERATION"))
            or re.search(r"\b(?:SAL\s+CR|SAL\s+FOR|MONTHLY\s+SAL|STAFF\s+SAL|NET\s+SAL|WAGES)\b|/(?:SAL|SALARY)/|^SAL[-/: ]", nar)
        ) and not any(l in nar for l in ("LOAN", "INSTANT", "SETU", "BABA", "4SURE", "MCLICK")):
            return "SALARY", 0.9, "narration:salary", "NARRATION_RULE"
        if any(k in nar for k in ("DISBURS", "FINCAP", "FINLEASE", "FINCORP", "LOAN", "CREDITS", "LENDING", "AMPIRE", "MONEYVIEW")):
            return "LOAN_DISBURSAL", 0.85, "narration:loan_disbursal", "NARRATION_RULE"
        if gateway_name:
            return "PAYMENT_GATEWAY", 0.92, f"narration:gateway_{gateway_name.lower()}", "NARRATION_RULE"
        if any(k in nar for k in ("DIVIDEND", "MUTUAL FUND", "REDEMPTION", "ZERODHA", "GROWW", "SECURITIES")):
            return "INVESTMENT", 0.75, "narration:investment", "NARRATION_RULE"
        if channel == "IMPS":
            return "IMPS_TRANSFER", 0.55, "channel:imps_transfer", "CHANNEL_ONLY"
        if channel == "NEFT":
            return "NEFT_TRANSFER", 0.55, "channel:neft_transfer", "CHANNEL_ONLY"
        if channel == "RTGS":
            return "RTGS_TRANSFER", 0.55, "channel:rtgs_transfer", "CHANNEL_ONLY"

    if tx_type == "DEBIT":
        debit_amt_dec = _d(tx.get("debit"), ZERO) or ZERO
        if debit_amt_dec <= Decimal("5.00") and (
            "UPI-AUTOPAY" in nar
            or "UPI AUTOPAY" in nar
            or "I MANDATE" in nar
            or any(k in nar for k in ("MANDATE REG", "ENACH REG", "NACH REG", "ECS REG", "MANDATE VERIF"))
        ):
            return "BANK_CHARGES", 0.92, "narration:mandate_verification", "NARRATION_RULE"
        if any(k in nar for k in ("SALARY", "PAYROLL")) and not any(l in nar for l in ("LOAN", "BOLT", "SETU", "BABA", "4SURE", "CHAMP", "MCLICK")):
            return "SALARY", 0.8, "narration:salary", "NARRATION_RULE"
        if any(
            k in nar
            for k in (
                "ACHINWDR-", "ACH INW", "EMI", "LOAN", "MAND DR", "INB E MANDATE", "NACH/",
                "FINCAP", "FINLEASE", "FINCORP", "FINSERV", "LENDING", "MUTHOOT", "HERO FIN",
                "KREDIT", "CREDITSEA", "AKARA CAPITAL", "BAJAJ FINANCE", "NAVI FINSERV",
                "CTRAZORPAY", "RAZORPAYSOFTWARE", "MPOKKET", "KISSHT", "PAYU FIN", "IIFL",
                "SMFG", "ADITYA BIRLA", "CHOLAMANDALAM",
            )
        ):
            return "EMI_LOAN", 0.85, "narration:loan_emi", "NARRATION_RULE"
        if gateway_name:
            return "PAYMENT_GATEWAY", 0.92, f"narration:gateway_{gateway_name.lower()}", "NARRATION_RULE"
        if any(k in nar for k in ("CREDIT CARD", "CREDITCARD", "CRED CLUB", "AMEX", "CARD PAYMENT", "CC PAYM", "CC AUG", "CC SEPT", "SBICARD", "RCOLLECTCC")):
            return "CREDIT_CARD", 0.85, "narration:credit_card", "NARRATION_RULE"
        if channel == "ATM" or any(k in nar for k in ("ATM WDL", "CASH WDL", "ATM CASH", "NFS/")):
            return "CASH_WITHDRAWAL", 0.95, "channel:atm", "CHANNEL_ONLY"
        if any(k in nar for k in ("SWIGGY", "ZOMATO", "MCDONALD", "STARBUCKS", "DOMINOS", "KFC", "RESTAURANT", "CAFE", "HOTEL", "CAKE", "KABAB")):
            return "FOOD_DINING", 0.85, "merchant:food", "MERCHANT_NAME"
        if any(k in nar for k in ("BLINKIT", "ZEPTO", "BIGBASKET", "INSTAMART", "DMART", "RELIANCE SMART", "SUPERMARKET", "GROCERY", "MILK", "AMAZONPAYGROCE")):
            return "GROCERIES", 0.85, "merchant:groceries", "MERCHANT_NAME"
        if any(k in nar for k in ("AMAZON", "FLIPKART", "MYNTRA", "AJIO", "NYKAA", "MEESHO", "APPLE", "CROMA", "EKART", "GOOGLE/UTIB/PLAYSTORE")):
            return "SHOPPING", 0.85, "merchant:shopping", "MERCHANT_NAME"
        if any(k in nar for k in ("BESCOM", "ELECTRICITY", "AIRTEL", "JIO", "VODAFONE", "BROADBAND", "WATER BILL", "GAS BILL", "RECHARGE", "JIOFIBER")):
            return "UTILITIES", 0.85, "merchant:utilities", "NARRATION_RULE"
        if any(k in nar for k in ("UBER", "OLA", "RAPIDO", "IRCTC", "MAKEMYTRIP", "INDIGO", "AIRLINE", "METRO")):
            return "TRAVEL", 0.85, "merchant:travel", "MERCHANT_NAME"
        if any(k in nar for k in ("PETROL", "DIESEL", "HPCL", "BPCL", "IOCL", "INDIAN OIL", "SHELL")):
            return "FUEL", 0.88, "merchant:fuel", "MERCHANT_NAME"
        if any(k in nar for k in ("PHARMACY", "APOLLO", "MEDPLUS", "HOSPITAL", "CLINIC", "1MG", "PHARMEASY", "SUN MEDI")):
            return "MEDICAL", 0.85, "merchant:medical", "MERCHANT_NAME"
        if any(k in nar for k in ("RENT", "NOBROKER", "LANDLORD")):
            return "RENT", 0.8, "narration:rent", "NARRATION_RULE"
        if any(k in nar for k in ("ZERODHA", "GROWW", "UPSTOX", "MUTUAL FUND", "SIP", "NSC", "PPF")):
            return "INVESTMENT", 0.85, "merchant:investment", "MERCHANT_NAME"
        if channel == "UPI":
            return "UPI_TRANSFER", 0.5, "channel:upi_p2p", "CHANNEL_ONLY"
        if channel == "IMPS":
            return "IMPS_TRANSFER", 0.55, "channel:imps_transfer", "CHANNEL_ONLY"
        if channel == "NEFT":
            return "NEFT_TRANSFER", 0.55, "channel:neft_transfer", "CHANNEL_ONLY"
        if channel == "RTGS":
            return "RTGS_TRANSFER", 0.55, "channel:rtgs_transfer", "CHANNEL_ONLY"

    return "OTHER", 0.35, "fallback:other", "NONE"


def build_analysis_report(
    ocr_result: Dict[str, Any],
    pdf_forensics: Dict[str, Any],
    filename: str,
) -> Dict[str, Any]:
    """Assemble the complete standardized BSA JSON report (Credit + FCU tampering)."""
    now = datetime.now().astimezone()
    sha256 = pdf_forensics["source_sha256"]
    report_id = f"BSA-{now.strftime('%Y%m%d')}-{sha256[:10].upper()}"

    pages = ocr_result.get("pages", [])
    doc_types = [p.get("document_type", "BANK_STATEMENT") for p in pages]
    is_bank_statement = any(dt == "BANK_STATEMENT" for dt in doc_types) or any(
        p.get("transactions") for p in pages
    )

    merged_header: Dict[str, Any] = {}
    for p in pages:
        hdr = p.get("header") or {}
        for k, v in hdr.items():
            if v is not None and v != "":
                if k in ("printed_closing_balance", "printed_total_debits", "printed_total_credits", "printed_debit_count", "printed_credit_count"):
                    merged_header[k] = v
                elif k not in merged_header or merged_header[k] is None:
                    merged_header[k] = v

    merged_header, metadata_field_evidence = normalize_bank_metadata(merged_header, pages)
    raw_page_texts = [p.get("raw_text") or p.get("ocr_text") or "" for p in pages]
    if any(raw_page_texts):
        det_printed = extract_printed_summary_from_text(raw_page_texts)
        for sk, sv in det_printed.items():
            if sv is not None and not merged_header.get(sk):
                merged_header[sk] = sv

    bank_metadata_conflict = bool(merged_header.get("_bank_metadata_conflict"))
    bank_conflict_reason = merged_header.get("_bank_metadata_conflict_reason")
    bank_detection_method = merged_header.get("_bank_detection_method") or "openai_hybrid+ifsc_registry"
    account_holder = merged_header.get("account_holder_name")
    currency = merged_header.get("currency") or "INR"
    bank_name = merged_header.get("bank_name") or "Unknown Bank"
    bank_code = merged_header.get("bank_code") or (
        merged_header.get("ifsc", "")[:4].upper() if merged_header.get("ifsc") else None
    )

    raw_transactions: List[Dict[str, Any]] = []
    ocr_pages_list: List[int] = []
    visual_anomalies: List[Dict[str, Any]] = []
    visual_scores: List[int] = []

    for p in pages:
        pnum = p.get("page_number", 1)
        if p.get("extraction_mode", "vision_ocr") == "vision_ocr":
            ocr_pages_list.append(pnum)
        vf = p.get("visual_forensics") or {}
        vscore = int(vf.get("visual_risk_score") or 0)
        visual_scores.append(vscore)
        if vf.get("is_visually_suspicious") or vscore >= 35:
            visual_anomalies.append(
                {
                    "page": pnum,
                    "visual_risk_score": vscore,
                    "observations": vf.get("observations") or [],
                }
            )
        for tx in p.get("transactions") or []:
            tx_copy = dict(tx)
            tx_copy["source_page"] = pnum
            raw_transactions.append(tx_copy)

    transactions: List[Dict[str, Any]] = []
    reverse_chronological = False
    if len(raw_transactions) >= 2:
        d_first = _parse_iso_date(raw_transactions[0].get("date"))
        d_last = _parse_iso_date(raw_transactions[-1].get("date"))
        if d_first and d_last and d_first > d_last:
            reverse_chronological = True
            raw_transactions = list(reversed(raw_transactions))

    prev_running_bal: Optional[Decimal] = None
    for idx, raw_rtx in enumerate(raw_transactions, start=1):
        rtx = repair_structural_transaction_artifacts(raw_rtx, prev_balance=prev_running_bal)
        debit_dec = _d(rtx.get("debit"), ZERO) or ZERO
        credit_dec = _d(rtx.get("credit"), ZERO) or ZERO
        tx_type = (rtx.get("transaction_type") or "").upper()
        if tx_type not in ("CREDIT", "DEBIT"):
            tx_type = "CREDIT" if credit_dec > ZERO else "DEBIT"
        if tx_type == "DEBIT" and debit_dec == ZERO and credit_dec > ZERO:
            debit_dec, credit_dec = credit_dec, ZERO
        elif tx_type == "CREDIT" and credit_dec == ZERO and debit_dec > ZERO:
            credit_dec, debit_dec = debit_dec, ZERO

        bal_dec = _d(rtx.get("balance"), None)
        if bal_dec is not None:
            prev_running_bal = bal_dec
        narration = (rtx.get("narration") or "").strip()
        nd = parse_narration_details(narration)
        raw_ch = (rtx.get("channel") or "OTHER").upper()
        channel = nd["channel"] if (raw_ch == "OTHER" or nd["is_mclick"] or nd["is_ach_mandate"] or nd["is_upi_reversal"]) else raw_ch
        raw_cp = (rtx.get("counterparty") or "").strip() or None
        cp = nd["counterparty"] if (not raw_cp or nd["counterparty"]) else raw_cp
        ref_no = rtx.get("reference_number") or nd["reference_number"]
        merchant_canonical = normalize_merchant_name(narration, cp)
        canonical_ent = merchant_canonical or (classify_lender_or_processor(cp or "", narration)["canonical_name"] if cp else None)
        tx_obj = {
            "id": f"T{idx:05d}",
            "source_row_number": rtx.get("source_row_number") or idx,
            "date": rtx.get("date") or "",
            "transaction_time": rtx.get("transaction_time"),
            "value_date": rtx.get("value_date") or rtx.get("date") or "",
            "narration": narration,
            "original_narration": rtx.get("narration") or narration,
            "narration_normalized": re.sub(r"\s+", " ", narration).upper(),
            "reference_number": ref_no,
            "cheque_number": rtx.get("cheque_number"),
            "umrn": nd.get("umrn"),
            "transaction_type": tx_type,
            "direction": tx_type,
            "debit": _fmt(debit_dec),
            "credit": _fmt(credit_dec),
            "balance": _fmt(bal_dec) if bal_dec is not None else None,
            "raw_debit_str": rtx.get("raw_debit_str"),
            "raw_credit_str": rtx.get("raw_credit_str"),
            "raw_balance_str": rtx.get("raw_balance_str"),
            "currency": currency,
            "channel": channel,
            "counterparty": cp,
            "merchant_canonical": merchant_canonical,
            "canonical_entity_id": re.sub(r"[^A-Z0-9]+", "_", canonical_ent.upper()).strip("_")[:40] if canonical_ent else None,
            "payment_gateway": nd["payment_gateway"],
            "return_classification": None,
            "ocr_confidence": rtx.get("ocr_confidence"),
            "extraction_confidence": float(rtx.get("extraction_confidence") or 0.92),
            "source_page": rtx.get("source_page", 1),
            "source_text": rtx.get("source_text") or None,
            "coordinates": rtx.get("coordinates") or None,
            "source_bbox": (rtx.get("coordinates") or {}).get("bbox") if isinstance(rtx.get("coordinates"), dict) else None,
            "flags": [],
            "review_flags": (["LOW_OCR_CONFIDENCE"] if rtx.get("low_conf_cells") else []),
        }
        cat, conf, rule, basis = _categorize_transaction(tx_obj, account_holder)
        tx_obj["category"] = cat
        tx_obj["category_confidence"] = conf
        tx_obj["category_rule"] = rule
        tx_obj["category_basis"] = basis
        tx_obj["classification_evidence"] = f"{basis}:{rule}"
        tx_obj["is_self_transfer"] = cat == "SELF_TRANSFER"
        amt_val_d = credit_dec if tx_type == "CREDIT" else debit_dec
        tx_obj["needs_review"] = (cat == "OTHER" and amt_val_d >= Decimal("5000.00")) or conf <= 0.45
        if tx_obj["needs_review"]:
            tx_obj["review_flags"].append("LOW_CONFIDENCE_CLASSIFICATION")
        ret_info = classify_return_event(tx_obj)
        if ret_info:
            tx_obj["return_classification"] = ret_info["classification"]
            if ret_info["is_confirmed_bounce"]:
                flag_name = "RETURN_CHARGE" if ret_info["kind"] == "RETURN_CHARGE" else "RETURN_EVENT"
                if flag_name not in tx_obj["flags"]:
                    tx_obj["flags"].append(flag_name)
                if "RETURN_CHARGE" not in tx_obj["flags"] and ret_info["kind"] == "RETURN_CHARGE":
                    tx_obj["flags"].append("RETURN_CHARGE")
            elif ret_info["classification"] == "UPI_REVERSAL":
                tx_obj["flags"].append("UPI_REVERSAL")
        elif cat == "BANK_CHARGES" and any(k in tx_obj["narration_normalized"] for k in ("RTNCHG", "RETURN", "BOUNCE", "RET ", "EMANCH")):
            tx_obj["flags"].append("RETURN_CHARGE")
        transactions.append(tx_obj)

    # Duplicate-looking groups: same date + amount + narration (or reference), ignoring distinct ref IDs
    dup_groups: Dict[Tuple[str, str, str, str], List[str]] = defaultdict(list)
    for t in transactions:
        amt = t["credit"] if t["transaction_type"] == "CREDIT" else t["debit"]
        ref_key = (t.get("reference_number") or "").strip().upper()
        dup_groups[(t["date"], amt, t["narration_normalized"], ref_key)].append(t["id"])
    dup_groups_filtered = [ids for ids in dup_groups.values() if len(ids) >= 2]
    dup_tx_ids = [tid for ids in dup_groups_filtered for tid in ids]
    for t in transactions:
        if t["id"] in dup_tx_ids and "DUPLICATE_LOOKING" not in t["flags"]:
            t["flags"].append("DUPLICATE_LOOKING")

    # Totals & Validation
    total_credits = sum((_d(t["credit"], ZERO) or ZERO for t in transactions), ZERO)
    total_debits = sum((_d(t["debit"], ZERO) or ZERO for t in transactions), ZERO)
    credit_count = sum(1 for t in transactions if t["transaction_type"] == "CREDIT")
    debit_count = sum(1 for t in transactions if t["transaction_type"] == "DEBIT")

    printed_open = _d(merged_header.get("printed_opening_balance"), None)
    printed_close = _d(merged_header.get("printed_closing_balance"), None)
    printed_debits = _d(merged_header.get("printed_total_debits"), None)
    printed_credits = _d(merged_header.get("printed_total_credits"), None)
    printed_debit_cnt = merged_header.get("printed_debit_count")
    printed_credit_cnt = merged_header.get("printed_credit_count")

    # Replace defaulted 0.00 / 0 unprinted summary fields with null when transactions exist
    if transactions:
        if printed_debits is not None and printed_debits == ZERO and total_debits > ZERO:
            printed_debits = None
        if printed_credits is not None and printed_credits == ZERO and total_credits > ZERO:
            printed_credits = None
        if printed_debit_cnt == 0 and debit_count > 0:
            printed_debit_cnt = None
        if printed_credit_cnt == 0 and credit_count > 0:
            printed_credit_cnt = None

    first_tx_bal = _d(transactions[0]["balance"], None) if transactions else None
    last_tx_bal = _d(transactions[-1]["balance"], None) if transactions else None

    # Guard against account/CIF numbers (>= 10-digit integers) leaked into printed_opening_balance
    sanitized_open_warning: Optional[str] = None
    if printed_open is not None and transactions and first_tx_bal is not None:
        fc0 = _d(transactions[0]["credit"], ZERO) or ZERO
        fd0 = _d(transactions[0]["debit"], ZERO) or ZERO
        implied_open0 = first_tx_bal - fc0 + fd0
        if (
            printed_open >= Decimal("1000000000")
            and printed_open == printed_open.to_integral_value()
            and abs(printed_open - implied_open0) > Decimal("10000000")
        ):
            sanitized_open_warning = (
                f"Header opening balance ({_fmt(printed_open)}) appears to be an ID/account number; "
                f"using balance derived from first transaction ({_fmt(implied_open0)})."
            )
            printed_open = None

    if printed_open is not None:
        opening_bal = printed_open
        opening_source = "statement"
    elif transactions and first_tx_bal is not None:
        first_c = _d(transactions[0]["credit"], ZERO) or ZERO
        first_d = _d(transactions[0]["debit"], ZERO) or ZERO
        opening_bal = first_tx_bal - first_c + first_d
        opening_source = "derived_from_first_transaction"
    else:
        opening_bal = ZERO
        opening_source = "unavailable"

    if printed_close is not None:
        closing_bal = printed_close
        closing_source = "statement"
    elif last_tx_bal is not None:
        closing_bal = last_tx_bal
        closing_source = "last_transaction"
    else:
        closing_bal = opening_bal + total_credits - total_debits
        closing_source = "computed"

    computed_closing = opening_bal + total_credits - total_debits
    net_cash_flow = total_credits - total_debits

    links_checked = 0
    chain_breaks: List[Dict[str, Any]] = []
    for i in range(1, len(transactions)):
        prev_b = _d(transactions[i - 1]["balance"], None)
        curr_b = _d(transactions[i]["balance"], None)
        if prev_b is not None and curr_b is not None:
            links_checked += 1
            c_amt = _d(transactions[i]["credit"], ZERO) or ZERO
            d_amt = _d(transactions[i]["debit"], ZERO) or ZERO
            expected_b = prev_b + c_amt - d_amt
            diff = curr_b - expected_b
            if abs(diff) > TOLERANCE:
                chain_breaks.append(
                    {
                        "prev_id": transactions[i - 1]["id"],
                        "curr_id": transactions[i]["id"],
                        "date": transactions[i]["date"],
                        "page": transactions[i]["source_page"],
                        "prev_balance": _fmt(prev_b),
                        "expected_balance": _fmt(expected_b),
                        "actual_balance": _fmt(curr_b),
                        "discrepancy": _fmt(diff),
                    }
                )
                transactions[i]["flags"].append("BALANCE_MISMATCH")

    open_first_passed = True
    open_first_expected = _fmt(opening_bal)
    open_first_actual = _fmt(opening_bal)
    if printed_open is not None and transactions and first_tx_bal is not None:
        fc = _d(transactions[0]["credit"], ZERO) or ZERO
        fd = _d(transactions[0]["debit"], ZERO) or ZERO
        implied_open = first_tx_bal - fc + fd
        open_first_actual = _fmt(implied_open)
        open_first_passed = abs(implied_open - printed_open) <= TOLERANCE

    eq_check_passed = abs(computed_closing - closing_bal) <= TOLERANCE

    # Independent verification vs derived opening balance
    if printed_open is not None and printed_close is not None and not chain_breaks and eq_check_passed and open_first_passed:
        verification_strength = "INDEPENDENT_PRINTED"
    elif not chain_breaks and eq_check_passed and links_checked > 0:
        verification_strength = "DERIVED_CHAIN_ONLY"
    else:
        verification_strength = "UNRECONCILED"

    # Section 5 additional financial integrity checks
    dual_pos_txs = [
        t["id"] for t in transactions
        if (_d(t["debit"], ZERO) or ZERO) > ZERO and (_d(t["credit"], ZERO) or ZERO) > ZERO
    ]
    dir_mismatch_txs = [
        t["id"] for t in transactions
        if (t["transaction_type"] == "CREDIT" and (_d(t["credit"], ZERO) or ZERO) <= ZERO)
        or (t["transaction_type"] == "DEBIT" and (_d(t["debit"], ZERO) or ZERO) <= ZERO)
    ]

    checks = [
        {
            "name": "running_balance_chain",
            "status": "PASSED" if len(chain_breaks) == 0 else "FAILED",
            "passed": len(chain_breaks) == 0,
            "expected": 0,
            "actual": len(chain_breaks),
            "message": (
                f"{links_checked - len(chain_breaks)} of {links_checked} consecutive balance links are consistent."
                if links_checked > 0
                else "Insufficient running balance values to verify chain."
            ),
        },
        {
            "name": "opening_balance_links_first_transaction",
            "status": "NOT_AVAILABLE" if printed_open is None else ("PASSED" if open_first_passed else "FAILED"),
            "passed": open_first_passed,
            "expected": open_first_expected,
            "actual": open_first_actual,
            "message": (
                "Printed opening balance was not found on statement; opening balance derived from first transaction."
                if printed_open is None
                else (
                    "Printed opening balance plus the first transaction equals its printed balance."
                    if open_first_passed
                    else "Printed opening balance does NOT reconcile with the first transaction balance."
                )
            ),
        },
        {
            "name": "opening_plus_credits_minus_debits_equals_closing",
            "status": "PASSED" if eq_check_passed else "FAILED",
            "passed": eq_check_passed,
            "expected": _fmt(closing_bal),
            "actual": _fmt(computed_closing),
            "message": "" if eq_check_passed else f"Computed closing ({_fmt(computed_closing)}) differs from closing ({_fmt(closing_bal)}).",
        },
        {
            "name": "printed_total_debits",
            "status": "NOT_AVAILABLE" if printed_debits is None else ("PASSED" if abs(printed_debits - total_debits) <= TOLERANCE else "FAILED"),
            "passed": True if printed_debits is None else (abs(printed_debits - total_debits) <= TOLERANCE),
            "expected": _fmt(printed_debits),
            "actual": _fmt(total_debits),
            "message": "Printed debit total absent on statement." if printed_debits is None else "",
        },
        {
            "name": "printed_total_credits",
            "status": "NOT_AVAILABLE" if printed_credits is None else ("PASSED" if abs(printed_credits - total_credits) <= TOLERANCE else "FAILED"),
            "passed": True if printed_credits is None else (abs(printed_credits - total_credits) <= TOLERANCE),
            "expected": _fmt(printed_credits),
            "actual": _fmt(total_credits),
            "message": "Printed credit total absent on statement." if printed_credits is None else "",
        },
        {
            "name": "printed_transaction_counts",
            "status": "NOT_AVAILABLE" if (printed_debit_cnt is None and printed_credit_cnt is None) else (
                "PASSED"
                if (printed_debit_cnt is None or int(printed_debit_cnt) == debit_count)
                and (printed_credit_cnt is None or int(printed_credit_cnt) == credit_count)
                else "FAILED"
            ),
            "passed": (
                (printed_debit_cnt is None or int(printed_debit_cnt) == debit_count)
                and (printed_credit_cnt is None or int(printed_credit_cnt) == credit_count)
            ),
            "expected": {"debit_count": printed_debit_cnt, "credit_count": printed_credit_cnt},
            "actual": {"debit_count": debit_count, "credit_count": credit_count},
            "message": "Printed transaction counts absent on statement." if (printed_debit_cnt is None and printed_credit_cnt is None) else "",
        },
        {
            "name": "no_dual_positive_amounts_and_direction_consistency",
            "status": "PASSED" if (not dual_pos_txs and not dir_mismatch_txs) else "FAILED",
            "passed": not dual_pos_txs and not dir_mismatch_txs,
            "expected": 0,
            "actual": len(dual_pos_txs) + len(dir_mismatch_txs),
            "message": "" if (not dual_pos_txs and not dir_mismatch_txs) else f"Dual/direction mismatch IDs: {(dual_pos_txs + dir_mismatch_txs)[:5]}",
        },
        {
            "name": "bank_metadata_consistency",
            "status": "FAILED" if bank_metadata_conflict else "PASSED",
            "passed": not bank_metadata_conflict,
            "expected": "Consistent header bank name and branch IFSC",
            "actual": bank_conflict_reason or f"{bank_name} ({bank_code or 'NO_CODE'})",
            "message": bank_conflict_reason or "",
        },
    ]

    validation_issues: List[Dict[str, Any]] = []
    if bank_metadata_conflict:
        validation_issues.append(
            {
                "code": "BANK_METADATA_CONFLICT",
                "severity": "MEDIUM",
                "message": bank_conflict_reason or "Conflicting issuing bank name and IFSC metadata detected; manual review required.",
                "transaction_ids": [],
                "page": 1,
                "details": {
                    "bank_name": bank_name,
                    "bank_code": bank_code,
                    "ifsc": merged_header.get("ifsc"),
                    "rejected_tx_ifsc": merged_header.get("_rejected_tx_ifsc"),
                },
            }
        )
    if sanitized_open_warning:
        validation_issues.append(
            {
                "code": "HEADER_OPENING_BALANCE_SANITIZED",
                "severity": "LOW",
                "message": sanitized_open_warning,
                "transaction_ids": [transactions[0]["id"]] if transactions else [],
                "page": 1,
            }
        )
    if chain_breaks:
        validation_issues.append(
            {
                "code": "RUNNING_BALANCE_BREAKS",
                "severity": "HIGH",
                "message": f"{len(chain_breaks)} running balance mismatch(es) detected between consecutive transactions.",
                "transaction_ids": [b["curr_id"] for b in chain_breaks[:20]],
                "page": chain_breaks[0]["page"],
                "details": {"breaks": chain_breaks[:10]},
            }
        )
    if dup_groups_filtered:
        validation_issues.append(
            {
                "code": "POSSIBLE_DUPLICATES",
                "severity": "INFO",
                "message": f"{len(dup_groups_filtered)} group(s) of transactions share date, amount and narration.",
                "transaction_ids": dup_tx_ids[:20],
                "page": None,
                "details": {},
            }
        )
    if printed_close is None and transactions:
        validation_issues.append(
            {
                "code": "CLOSING_BALANCE_NOT_PRINTED",
                "severity": "INFO",
                "message": "No printed closing balance was found; using last extracted transaction balance.",
                "transaction_ids": [],
                "page": None,
                "details": {},
            }
        )

    all_checks_passed = all(c["passed"] for c in checks)
    reconciled = all_checks_passed and (links_checked > 0 or len(transactions) > 0)

    # Dates & period coverage
    parsed_dates = [d for d in (_parse_iso_date(t["date"]) for t in transactions) if d is not None]
    first_tx_date = min(parsed_dates).isoformat() if parsed_dates else None
    last_tx_date = max(parsed_dates).isoformat() if parsed_dates else None

    period_start = merged_header.get("period_start") or first_tx_date
    period_end = merged_header.get("period_end") or last_tx_date
    p_start_dt = _parse_iso_date(period_start)
    p_end_dt = _parse_iso_date(period_end)
    if p_start_dt and p_end_dt and p_end_dt >= p_start_dt:
        days_covered = (p_end_dt - p_start_dt).days + 1
        months_covered = f"{days_covered / 30.4375:.2f}"
    else:
        days_covered = 0
        months_covered = "0.00"

    # Monthly aggregation & EOD series
    monthly_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    tx_by_date: Dict[date, List[Dict[str, Any]]] = defaultdict(list)
    for t in transactions:
        dt = _parse_iso_date(t["date"])
        if dt:
            monthly_map[dt.strftime("%Y-%m")].append(t)
            tx_by_date[dt].append(t)

    eod_series: List[Dict[str, str]] = []
    if p_start_dt and p_end_dt and p_end_dt >= p_start_dt and days_covered <= 1100:
        cur_bal = opening_bal
        cur_dt = p_start_dt
        while cur_dt <= p_end_dt:
            day_txs = tx_by_date.get(cur_dt, [])
            if day_txs:
                last_b = _d(day_txs[-1]["balance"], None)
                if last_b is not None:
                    cur_bal = last_b
                else:
                    for dt_tx in day_txs:
                        cur_bal = cur_bal + (_d(dt_tx["credit"], ZERO) or ZERO) - (_d(dt_tx["debit"], ZERO) or ZERO)
            eod_series.append({"date": cur_dt.isoformat(), "balance": _fmt(cur_bal) or "0.00"})
            cur_dt += timedelta(days=1)

    eod_balances = [_d(e["balance"], ZERO) or ZERO for e in eod_series]
    adb = (sum(eod_balances, ZERO) / Decimal(len(eod_balances))) if eod_balances else ZERO
    min_eod_entry = min(eod_series, key=lambda x: _d(x["balance"], ZERO) or ZERO) if eod_series else None
    max_eod_entry = max(eod_series, key=lambda x: _d(x["balance"], ZERO) or ZERO) if eod_series else None
    obs_balances = [b for b in (_d(t["balance"], None) for t in transactions) if b is not None]
    min_obs_bal = min(obs_balances) if obs_balances else opening_bal
    max_obs_bal = max(obs_balances) if obs_balances else opening_bal
    neg_days = sum(1 for b in eod_balances if b < ZERO)
    first_neg = next((e["date"] for e in eod_series if (_d(e["balance"], ZERO) or ZERO) < ZERO), None)
    low_1k_days = sum(1 for b in eod_balances if b < Decimal("1000.00"))
    low_10k_days = sum(1 for b in eod_balances if b < Decimal("10000.00"))

    monthly_list: List[Dict[str, Any]] = []
    eod_by_month: Dict[str, List[Decimal]] = defaultdict(list)
    for e in eod_series:
        eod_by_month[e["date"][:7]].append(_d(e["balance"], ZERO) or ZERO)

    sorted_months = sorted(set(monthly_map.keys()) | set(eod_by_month.keys()))
    running_month_open: Optional[Decimal] = opening_bal
    for idx_m, mkey in enumerate(sorted_months):
        mtxs = monthly_map.get(mkey, [])
        m_credits = sum((_d(t["credit"], ZERO) or ZERO for t in mtxs), ZERO)
        m_debits = sum((_d(t["debit"], ZERO) or ZERO for t in mtxs), ZERO)
        m_cash_wdl = sum((_d(t["debit"], ZERO) or ZERO for t in mtxs if t["category"] == "CASH_WITHDRAWAL"), ZERO)
        m_cash_dep = sum((_d(t["credit"], ZERO) or ZERO for t in mtxs if t["category"] == "CASH_DEPOSIT"), ZERO)
        m_ext_cr = sum((_d(t["credit"], ZERO) or ZERO for t in mtxs if not t["is_self_transfer"] and t["category"] != "REFUND_REVERSAL"), ZERO)
        m_earned_cr = sum(
            (
                _d(t["credit"], ZERO) or ZERO
                for t in mtxs
                if not t["is_self_transfer"] and t["category"] not in ("REFUND_REVERSAL", "LOAN_DISBURSAL", "PAYMENT_GATEWAY")
            ),
            ZERO,
        )
        m_eods = eod_by_month.get(mkey, [])
        m_adb = (sum(m_eods, ZERO) / Decimal(len(m_eods))) if m_eods else ZERO

        # True opening balance of month: previous month's closing balance (or statement opening balance / first-tx derived)
        if idx_m == 0:
            m_open = opening_bal
        elif running_month_open is not None:
            m_open = running_month_open
        elif mtxs and _d(mtxs[0]["balance"], None) is not None:
            b0 = _d(mtxs[0]["balance"], ZERO) or ZERO
            c0 = _d(mtxs[0]["credit"], ZERO) or ZERO
            d0 = _d(mtxs[0]["debit"], ZERO) or ZERO
            m_open = b0 - c0 + d0
        else:
            m_open = m_eods[0] if m_eods else None

        m_close = m_eods[-1] if m_eods else (
            (m_open + m_credits - m_debits) if m_open is not None else None
        )
        running_month_open = m_close

        # Exact calendar-month partial check
        is_partial = len(m_eods) < 25
        try:
            yr_m, mo_m = map(int, mkey.split("-"))
            dim = calendar.monthrange(yr_m, mo_m)[1]
            m_first_cal = date(yr_m, mo_m, 1)
            m_last_cal = date(yr_m, mo_m, dim)
            if p_start_dt and p_end_dt:
                is_partial = (p_start_dt > m_first_cal) or (p_end_dt < m_last_cal) or (len(m_eods) < dim)
            else:
                is_partial = len(m_eods) < dim
        except Exception:
            pass

        try:
            label = datetime.strptime(mkey, "%Y-%m").strftime("%b %Y")
        except ValueError:
            label = mkey
        monthly_list.append(
            {
                "month": mkey,
                "label": label,
                "partial_month": is_partial,
                "days_observed": len(m_eods),
                "transaction_count": len(mtxs),
                "credit_count": sum(1 for t in mtxs if t["transaction_type"] == "CREDIT"),
                "debit_count": sum(1 for t in mtxs if t["transaction_type"] == "DEBIT"),
                "total_credits": _fmt(m_credits),
                "total_debits": _fmt(m_debits),
                "net_cash_flow": _fmt(m_credits - m_debits),
                "external_credits": _fmt(m_ext_cr),
                "earned_credits": _fmt(m_earned_cr),
                "cash_withdrawals": _fmt(m_cash_wdl),
                "cash_deposits": _fmt(m_cash_dep),
                "opening_balance": _fmt(m_open),
                "closing_balance": _fmt(m_close),
                "average_daily_balance": _fmt(m_adb),
                "min_eod_balance": _fmt(min(m_eods)) if m_eods else None,
                "max_eod_balance": _fmt(max(m_eods)) if m_eods else None,
            }
        )

    # ===== INCOME UNDERWRITING ANALYTICS =====
    months_div = max(Decimal("1.0"), _d(months_covered, Decimal("1.0")) or Decimal("1.0"))
    self_in_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["is_self_transfer"]]
    refund_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["category"] == "REFUND_REVERSAL"]
    loan_disb_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["category"] == "LOAN_DISBURSAL"]
    inv_in_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["category"] == "INVESTMENT"]
    int_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["category"] == "INTEREST"]
    pension_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["category"] == "PENSION"]
    cash_dep_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["category"] == "CASH_DEPOSIT"]
    gateway_in_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["category"] == "PAYMENT_GATEWAY"]
    salary_txs = [t for t in transactions if t["transaction_type"] == "CREDIT" and t["category"] == "SALARY"]

    def _credit_bucket(bucket_txs: List[Dict[str, Any]]) -> Dict[str, Any]:
        amt = sum((_d(t["credit"], ZERO) or ZERO for t in bucket_txs), ZERO)
        return {
            "amount": _fmt(amt),
            "count": len(bucket_txs),
            "pct_of_credits": _pct_str(amt, total_credits),
        }

    self_in_bucket = _credit_bucket(self_in_txs)
    refund_bucket = _credit_bucket(refund_txs)
    loan_disb_bucket = _credit_bucket(loan_disb_txs)
    inv_in_bucket = _credit_bucket(inv_in_txs)
    int_bucket = _credit_bucket(int_txs)
    pension_bucket = _credit_bucket(pension_txs)
    cash_dep_bucket = _credit_bucket(cash_dep_txs)
    gateway_in_bucket = _credit_bucket(gateway_in_txs)

    monthly_coverage_days = {m["month"]: int(m.get("days_observed") or 30) for m in monthly_list}
    salary_info = analyze_salary_intelligence(
        salary_txs, transactions, eod_series, monthly_coverage_days=monthly_coverage_days
    )

    ext_inflow_total = sum(
        (_d(t["credit"], ZERO) or ZERO for t in transactions if t["transaction_type"] == "CREDIT" and not t["is_self_transfer"] and t["category"] != "REFUND_REVERSAL"),
        ZERO,
    )
    earned_inflow_total = sum(
        (
            _d(t["credit"], ZERO) or ZERO
            for t in transactions
            if t["transaction_type"] == "CREDIT"
            and not t["is_self_transfer"]
            and t["category"] not in ("REFUND_REVERSAL", "LOAN_DISBURSAL", "PAYMENT_GATEWAY")
        ),
        ZERO,
    )
    avg_monthly_ext_inflow = ext_inflow_total / months_div

    full_month_earned = [float(_d(m.get("earned_credits"), ZERO) or ZERO) for m in monthly_list if not m["partial_month"]]
    all_month_earned = [float(_d(m.get("earned_credits"), ZERO) or ZERO) for m in monthly_list]
    earned_series = full_month_earned if len(full_month_earned) >= 2 else all_month_earned

    if len(salary_info.get("months") or []) >= 2 and salary_info.get("monthly_median"):
        est_monthly_income = _d(salary_info["monthly_median"], ZERO) or ZERO
        est_income_basis = (
            f"Median monthly salary across {len(salary_info['months'])} month(s) "
            "(excludes loan disbursals, MClick gateway inflows, self-transfers, and refunds)"
        )
        sal_m_agg: Dict[str, float] = defaultdict(float)
        for rec in salary_info.get("records") or []:
            mkey = rec.get("salary_month") or (rec.get("credit_date") or "")[:7]
            sal_m_agg[mkey] += float(_d(rec.get("amount"), ZERO) or ZERO)
        income_series = [v for _, v in sorted(sal_m_agg.items())] or earned_series
        inc_cv = salary_info.get("variation_cv_pct") or _cv_pct(income_series)
    elif len(earned_series) >= 2:
        est_monthly_income = Decimal(str(statistics.median(earned_series))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        est_income_basis = (
            "Median monthly non-loan earned inflow over full months (excludes loan disbursals, MClick gateway inflows, self-transfers, and refunds)"
            if len(full_month_earned) >= 2
            else "Median monthly non-loan earned inflow across observed months (excludes loan disbursals, MClick gateway inflows, self-transfers, and refunds)"
        )
        income_series = earned_series
        inc_cv = _cv_pct(income_series)
    else:
        est_monthly_income = (earned_inflow_total / months_div).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        est_income_basis = "Average monthly non-loan earned inflow (fewer than 2 full months available; excludes loan disbursals & MClick)"
        income_series = earned_series
        inc_cv = _cv_pct(income_series)

    inc_cv_f = float(inc_cv)
    stability_label = (
        "INSUFFICIENT_DATA" if len(income_series) < 2
        else ("HIGH" if inc_cv_f <= 20.0 else ("MODERATE" if inc_cv_f <= 50.0 else "VOLATILE"))
    )

    salary_total = _d(salary_info.get("total"), ZERO) or ZERO
    salary_months = salary_info.get("months") or []
    salary_monthly_median = salary_info.get("monthly_median")

    # Recurring credits by source
    cr_by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in transactions:
        if t["transaction_type"] == "CREDIT" and not t["is_self_transfer"] and t["category"] not in ("REFUND_REVERSAL", "PAYMENT_GATEWAY"):
            src = (t["counterparty"] or t["narration"][:32] or "UNKNOWN").strip()
            cr_by_source[src].append(t)

    total_cal_months = max(1, len(monthly_list))
    recurring_credits: List[Dict[str, Any]] = []
    for src, stxs in cr_by_source.items():
        s_months = sorted({t["date"][:7] for t in stxs if len(t["date"]) >= 7})
        if len(s_months) < 2 or len(stxs) < 2:
            continue
        amts = [float(_d(t["credit"], ZERO) or ZERO) for t in stxs]
        days = [_parse_iso_date(t["date"]).day for t in stxs if _parse_iso_date(t["date"])]
        tot = sum((_d(t["credit"], ZERO) or ZERO for t in stxs), ZERO)
        med = Decimal(str(statistics.median(amts))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        dates_s = sorted(t["date"] for t in stxs if t["date"])
        recurring_credits.append(
            {
                "occurrences": len(stxs),
                "months": s_months,
                "month_count": len(s_months),
                "total": _fmt(tot),
                "median_amount": _fmt(med),
                "min_amount": _fmt(Decimal(str(min(amts)))),
                "max_amount": _fmt(Decimal(str(max(amts)))),
                "amount_cv_pct": _cv_pct(amts),
                "typical_day_of_month": int(statistics.median(days)) if days else None,
                "first_date": dates_s[0] if dates_s else None,
                "last_date": dates_s[-1] if dates_s else None,
                "source": src,
                "monthly_estimate": _fmt(med),
                "coverage_pct": f"{(len(s_months) / total_cal_months * 100):.2f}",
                "is_salary_labelled": any(t["category"] == "SALARY" for t in stxs),
                "evidence": [
                    {"transaction_id": t["id"], "date": t["date"], "amount": t["credit"], "type": "CREDIT"}
                    for t in stxs[:12]
                ],
            }
        )
    recurring_credits.sort(key=lambda x: (_d(x["total"], ZERO) or ZERO), reverse=True)

    # ===== EXPENSE / CHANNEL / TOP COUNTERPARTIES =====
    cat_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"amount": ZERO, "count": 0, "confs": []})
    outflow_modes_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"amount": ZERO, "count": 0})
    inflow_modes_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"amount": ZERO, "count": 0})
    top_dest_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"amount": ZERO, "count": 0, "type": "EXTERNAL"})
    top_src_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"amount": ZERO, "count": 0, "type": "EXTERNAL"})

    for t in transactions:
        if t["transaction_type"] == "DEBIT":
            amt = _d(t["debit"], ZERO) or ZERO
            c = t["category"]
            cat_agg[c]["amount"] += amt
            cat_agg[c]["count"] += 1
            cat_agg[c]["confs"].append(t["category_confidence"])
            ch = t["channel"]
            outflow_modes_agg[ch]["amount"] += amt
            outflow_modes_agg[ch]["count"] += 1
            dest = t["counterparty"] or t["narration"][:32] or "UNKNOWN"
            top_dest_agg[dest]["amount"] += amt
            top_dest_agg[dest]["count"] += 1
            if t["is_self_transfer"]:
                top_dest_agg[dest]["type"] = "SELF"
        else:
            amt = _d(t["credit"], ZERO) or ZERO
            ch = t["channel"]
            inflow_modes_agg[ch]["amount"] += amt
            inflow_modes_agg[ch]["count"] += 1
            src = t["counterparty"] or t["narration"][:32] or "UNKNOWN"
            top_src_agg[src]["amount"] += amt
            top_src_agg[src]["count"] += 1
            if t["is_self_transfer"]:
                top_src_agg[src]["type"] = "SELF"

    categories_list = sorted(
        [
            {
                "category": k,
                "label": CATEGORY_LABELS.get(k, k),
                "amount": _fmt(v["amount"]),
                "count": v["count"],
                "pct_of_debits": _pct_str(v["amount"], total_debits),
                "monthly_average": _fmt(v["amount"] / months_div),
                "average_confidence": round(sum(v["confs"]) / len(v["confs"]), 2),
            }
            for k, v in cat_agg.items()
        ],
        key=lambda x: _d(x["amount"], ZERO) or ZERO,
        reverse=True,
    )

    outflow_modes = sorted(
        [{"channel": k, "label": k, "count": v["count"], "amount": _fmt(v["amount"]), "pct": _pct_str(v["amount"], total_debits)} for k, v in outflow_modes_agg.items()],
        key=lambda x: _d(x["amount"], ZERO) or ZERO,
        reverse=True,
    )
    inflow_modes = sorted(
        [{"channel": k, "label": k, "count": v["count"], "amount": _fmt(v["amount"]), "pct": _pct_str(v["amount"], total_credits)} for k, v in inflow_modes_agg.items()],
        key=lambda x: _d(x["amount"], ZERO) or ZERO,
        reverse=True,
    )
    top_destinations = sorted(
        [{"destination": k, "count": v["count"], "amount": _fmt(v["amount"]), "pct_of_debits": _pct_str(v["amount"], total_debits), "type": v["type"]} for k, v in top_dest_agg.items()],
        key=lambda x: _d(x["amount"], ZERO) or ZERO,
        reverse=True,
    )[:10]
    top_income_sources = sorted(
        [{"source": k, "amount": _fmt(v["amount"]), "count": v["count"], "pct_of_credits": _pct_str(v["amount"], total_credits), "type": v["type"]} for k, v in top_src_agg.items()],
        key=lambda x: _d(x["amount"], ZERO) or ZERO,
        reverse=True,
    )[:10]
    largest_debits = sorted(
        [{"transaction_id": t["id"], "date": t["date"], "amount": t["debit"], "type": "DEBIT", "counterparty": t["counterparty"] or t["narration"][:40], "category": t["category"]} for t in transactions if t["transaction_type"] == "DEBIT"],
        key=lambda x: _d(x["amount"], ZERO) or ZERO,
        reverse=True,
    )[:10]

    # ===== EMI & REPAYMENT OBLIGATIONS =====
    emi_txs = [
        t for t in transactions
        if t["transaction_type"] == "DEBIT"
        and t["category"] == "EMI_LOAN"
        and t.get("return_classification") != "MANDATE_REGISTRATION_CHARGE"
        and (_d(t.get("debit"), ZERO) or ZERO) > Decimal("5.00")
    ]
    cc_txs = [t for t in transactions if t["transaction_type"] == "DEBIT" and t["category"] == "CREDIT_CARD"]
    unspec_nach_txs = [
        t for t in transactions
        if t["transaction_type"] == "DEBIT" and t["channel"] == "NACH" and t["category"] not in ("BANK_CHARGES", "EMI_LOAN")
    ]

    def _clean_lender_name(tx: Dict[str, Any]) -> str:
        raw = (tx.get("counterparty") or tx.get("narration") or "UNKNOWN").strip()
        raw = re.sub(r"^\s*(?:ACHINWDR|ACH INW|MAND DR|NACH)-?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"/\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?.*$", "", raw).strip(" /:-")
        return (raw or tx.get("narration", "UNKNOWN")[:30]).strip()

    repayment_by_lender: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in emi_txs:
        repayment_by_lender[_clean_lender_name(t)].append(t)

    # Sub-cluster each lender by approximate EMI amount bucket (~8% tolerance)
    # so multiple active loans with the same lender (e.g. Rs 36,963 + Rs 1,236) don't distort CV%.
    repayment_groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    for payee, ptxs in repayment_by_lender.items():
        clusters: List[Tuple[float, List[Dict[str, Any]]]] = []
        for t in sorted(ptxs, key=lambda x: float(_d(x["debit"], ZERO) or ZERO)):
            val = float(_d(t["debit"], ZERO) or ZERO)
            placed = False
            for idx_c, (seed, c_list) in enumerate(clusters):
                tol = max(75.0, seed * 0.08)
                if abs(val - seed) <= tol:
                    c_list.append(t)
                    placed = True
                    break
            if not placed:
                clusters.append((val, [t]))
        for c_idx, (_, c_list) in enumerate(clusters):
            label = payee if len(clusters) == 1 else f"{payee} (Loan #{c_idx + 1})"
            repayment_groups.append((label, c_list))

    recurring_obligations: List[Dict[str, Any]] = []
    other_repayment_debits: List[Dict[str, Any]] = []
    for payee, ptxs in repayment_groups:
        p_months = sorted({t["date"][:7] for t in ptxs if len(t["date"]) >= 7})
        amts = [float(_d(t["debit"], ZERO) or ZERO) for t in ptxs]
        days = [_parse_iso_date(t["date"]).day for t in ptxs if _parse_iso_date(t["date"])]
        tot = sum((_d(t["debit"], ZERO) or ZERO for t in ptxs), ZERO)
        med = Decimal(str(statistics.median(amts))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        cv_f = float(_cv_pct(amts))
        dates_s = sorted(t["date"] for t in ptxs if t["date"])
        is_confirmed_recurring = len(p_months) >= 2 and cv_f <= 15.0
        lp_info = classify_lender_or_processor(payee, ptxs[0].get("narration") or "")
        entry = {
            "lender_or_payee": payee,
            "canonical_lender": lp_info["canonical_name"],
            "lender_verified": lp_info["lender_verified"],
            "is_payment_processor_only": lp_info["is_payment_processor_only"],
            "processor_name": lp_info["processor_name"],
            "type": "PROCESSOR_MANDATE" if lp_info["is_payment_processor_only"] else "LOAN_EMI",
            "basis": "recurring_emi_pattern" if is_confirmed_recurring else "loan_or_nach_debit",
            "confidence": 0.85 if (is_confirmed_recurring and lp_info["lender_verified"]) else (0.6 if is_confirmed_recurring else 0.4),
            "estimated_monthly_amount": _fmt(med),
            "amount_cv_pct": f"{cv_f:.2f}",
            "occurrences": len(ptxs),
            "months_seen": len(p_months),
            "months": p_months,
            "total_paid": _fmt(tot),
            "first_date": dates_s[0] if dates_s else None,
            "last_date": dates_s[-1] if dates_s else None,
            "typical_day_of_month": int(statistics.median(days)) if days else None,
            "status": "ACTIVE" if is_confirmed_recurring else "SEEN_RECENTLY",
            "evidence_level": "CONFIRMED" if is_confirmed_recurring else "POSSIBLE",
            "evidence": [{"transaction_id": t["id"], "date": t["date"], "amount": t["debit"], "type": "DEBIT", "source_page": t["source_page"]} for t in ptxs[:10]],
        }
        if is_confirmed_recurring:
            recurring_obligations.append(entry)
        else:
            other_repayment_debits.append(entry)
    recurring_obligations.sort(key=lambda x: _d(x["estimated_monthly_amount"], ZERO) or ZERO, reverse=True)
    other_repayment_debits.sort(key=lambda x: _d(x["total_paid"], ZERO) or ZERO, reverse=True)

    verified_lender_obligations = [o for o in recurring_obligations if not o["is_payment_processor_only"]]
    processor_collected_obligations = [o for o in recurring_obligations if o["is_payment_processor_only"]]

    est_monthly_emi = sum((_d(o["estimated_monthly_amount"], ZERO) or ZERO for o in recurring_obligations), ZERO)
    verified_lender_monthly_emi = sum((_d(o["estimated_monthly_amount"], ZERO) or ZERO for o in verified_lender_obligations), ZERO)
    processor_mandate_monthly_emi = sum((_d(o["estimated_monthly_amount"], ZERO) or ZERO for o in processor_collected_obligations), ZERO)
    probable_monthly_emi = sum((_d(o["estimated_monthly_amount"], ZERO) or ZERO for o in other_repayment_debits), ZERO)
    emi_total = sum((_d(t["debit"], ZERO) or ZERO for t in emi_txs), ZERO)
    cc_total = sum((_d(t["debit"], ZERO) or ZERO for t in cc_txs), ZERO)
    unspec_nach_total = sum((_d(t["debit"], ZERO) or ZERO for t in unspec_nach_txs), ZERO)
    total_repayment_debits = emi_total + cc_total

    foir_pct = _pct_str(est_monthly_emi, est_monthly_income) if (recurring_obligations and est_monthly_income > ZERO) else None
    verified_lender_foir_pct = _pct_str(verified_lender_monthly_emi, est_monthly_income) if (verified_lender_obligations and est_monthly_income > ZERO) else None
    foir_probable_pct = _pct_str(est_monthly_emi + probable_monthly_emi, est_monthly_income) if ((recurring_obligations or other_repayment_debits) and est_monthly_income > ZERO) else None

    # Monthly FOIR breakdown across observed months
    verified_tx_ids = {ev["transaction_id"] for o in verified_lender_obligations for ev in o["evidence"]}
    recurring_tx_ids = {ev["transaction_id"] for o in recurring_obligations for ev in o["evidence"]}
    sal_by_month = {r["salary_month"]: Decimal("0.00") for r in salary_info.get("records") or [] if r.get("salary_month")}
    for r in salary_info.get("records") or []:
        if r.get("salary_month"):
            sal_by_month[r["salary_month"]] += _d(r.get("amount"), ZERO) or ZERO
    monthly_foir: List[Dict[str, Any]] = []
    for m_item in monthly_list:
        mkey = m_item["month"]
        m_elig_inc = sal_by_month.get(mkey) or (_d(m_item.get("earned_credits"), ZERO) or ZERO)
        m_emi_all = sum((_d(t["debit"], ZERO) or ZERO for t in monthly_map.get(mkey, []) if t["id"] in recurring_tx_ids or (t["transaction_type"] == "DEBIT" and t["category"] == "EMI_LOAN")), ZERO)
        m_emi_ver = sum((_d(t["debit"], ZERO) or ZERO for t in monthly_map.get(mkey, []) if t["id"] in verified_tx_ids or (t["transaction_type"] == "DEBIT" and t["category"] == "EMI_LOAN" and not classify_lender_or_processor(_clean_lender_name(t), t.get("narration") or "")["is_payment_processor_only"])), ZERO)
        monthly_foir.append(
            {
                "month": mkey,
                "label": m_item["label"],
                "eligible_income": _fmt(m_elig_inc),
                "total_emi_paid": _fmt(m_emi_all),
                "verified_lender_emi_paid": _fmt(m_emi_ver),
                "foir_pct": _pct_str(m_emi_all, m_elig_inc) if m_elig_inc > ZERO else None,
                "verified_lender_foir_pct": _pct_str(m_emi_ver, m_elig_inc) if m_elig_inc > ZERO else None,
            }
        )

    # ===== MANDATES, NACH / ECS / ACH & BOUNCE ENGINE =====
    bounce_txs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    upi_reversal_txs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    gst_return_txs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    mandate_reg_txs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    successful_nach_txs: List[Dict[str, Any]] = []
    bounce_classification_counts: Counter = Counter()

    for t in transactions:
        rinfo = classify_return_event(t)
        if rinfo:
            bounce_classification_counts[rinfo["classification"]] += 1
            if rinfo["is_confirmed_bounce"]:
                bounce_txs.append((t, rinfo))
            elif rinfo["classification"] == "UPI_REVERSAL":
                upi_reversal_txs.append((t, rinfo))
            elif rinfo["classification"] == "GST_ON_RETURN_CHARGE":
                gst_return_txs.append((t, rinfo))
            elif rinfo["classification"] == "MANDATE_REGISTRATION_CHARGE":
                mandate_reg_txs.append((t, rinfo))
        elif t["transaction_type"] == "DEBIT" and (t["channel"] == "NACH" or t["category"] == "EMI_LOAN"):
            u_nar = t["narration_normalized"]
            if any(k in u_nar for k in ("NACH", "ACH", "ECS", "ENACH", "MAND", "AUTO DEBIT")):
                successful_nach_txs.append(t)

    successful_nach_total = sum((_d(t["debit"], ZERO) or ZERO for t in successful_nach_txs), ZERO)
    gst_return_total = sum((_d(t["debit"], ZERO) or ZERO for t, _ in gst_return_txs), ZERO)
    distinct_ret_refs = sorted(
        {
            str(t.get("reference_number")).strip()
            for t, _ in bounce_txs
            if t.get("reference_number")
        }
    )
    lender_return_hist: Dict[str, int] = defaultdict(int)
    for bt, _ in bounce_txs:
        lp = (bt.get("counterparty") or "UNKNOWN").strip()
        lender_return_hist[lp] += 1

    charge_only_txs = [(t, r) for t, r in bounce_txs if r["kind"] == "RETURN_CHARGE"]
    rejected_inst_txs = [(t, r) for t, r in bounce_txs if r["kind"] != "RETURN_CHARGE"]
    bounce_total = sum(
        ((_d(t["debit"], ZERO) or ZERO) if t["transaction_type"] == "DEBIT" else (_d(t["credit"], ZERO) or ZERO) for t, r in charge_only_txs),
        ZERO,
    )
    returned_amt_values = [
        _d(r["returned_amount"], ZERO) or ZERO
        for _, r in bounce_txs
        if r.get("returned_amount") is not None
    ]
    returned_payment_total = sum(returned_amt_values, ZERO) if returned_amt_values else None
    last_bounce_date = max((t["date"] for t, _ in bounce_txs if t.get("date")), default=None)

    incidents: List[Dict[str, Any]] = []
    confirmed_events: List[Dict[str, Any]] = []
    events_by_month: Dict[str, int] = defaultdict(int)
    nach_ret_count = 0
    cheque_ret_count = 0

    for idx, (bt, rinfo) in enumerate(bounce_txs, start=1):
        inc_id = f"R{idx:03d}"
        inst = rinfo["instrument"]
        is_cheque = inst == "CHEQUE"
        is_nach = inst in ("NACH_ECS", "ACH")
        if is_cheque:
            cheque_ret_count += 1
        elif is_nach:
            nach_ret_count += 1
        if len(bt["date"]) >= 7:
            events_by_month[bt["date"][:7]] += 1
        ev_amt = bt["debit"] if bt["transaction_type"] == "DEBIT" else bt["credit"]
        ev = {
            "transaction_id": bt["id"],
            "date": bt["date"],
            "amount": ev_amt,
            "type": bt["transaction_type"],
            "kind": rinfo["kind"],
            "classification": rinfo["classification"],
            "role": rinfo["kind"],
            "reference": bt["reference_number"],
            "source_page": bt["source_page"],
            "status": rinfo["status"],
            "channel": bt["channel"],
            "nach_ecs": is_nach,
            "cheque": is_cheque,
            "returned_amount": rinfo.get("returned_amount"),
            "incident_id": inc_id,
        }
        confirmed_events.append(ev)
        incidents.append(
            {
                "incident_id": inc_id,
                "reference": bt["reference_number"],
                "date": bt["date"],
                "instrument": inst,
                "classification": rinfo["classification"],
                "direction": "OUTGOING" if bt["transaction_type"] == "DEBIT" else "INCOMING",
                "status": rinfo["status"],
                "evidence": rinfo["kind"],
                "returned_amount": rinfo.get("returned_amount"),
                "charges_total": ev_amt if rinfo["kind"] == "RETURN_CHARGE" else "0.00",
                "charge_count": 1 if rinfo["kind"] == "RETURN_CHARGE" else 0,
                "reason": rinfo["reason"],
                "original": None,
                "entries": [ev],
                "source_pages": [bt["source_page"]],
                "confidence": rinfo["confidence"],
            }
        )

    unclear_events: List[Dict[str, Any]] = []
    seen_unclear_ids = set()
    for t, rinfo in upi_reversal_txs:
        seen_unclear_ids.add(t["id"])
        unclear_events.append(
            {
                "transaction_id": t["id"],
                "date": t["date"],
                "amount": t["credit"] if t["transaction_type"] == "CREDIT" else t["debit"],
                "type": t["transaction_type"],
                "kind": "UPI_REVERSAL",
                "classification": "UPI_REVERSAL",
                "status": "UNCLEAR",
                "note": "UPI reversal, not necessarily a loan bounce",
                "channel": t["channel"],
                "source_page": t["source_page"],
            }
        )
    for t in refund_txs:
        if t["id"] in seen_unclear_ids:
            continue
        unclear_events.append(
            {
                "transaction_id": t["id"],
                "date": t["date"],
                "amount": t["credit"] if t["transaction_type"] == "CREDIT" else t["debit"],
                "type": t["transaction_type"],
                "kind": "REVERSAL_WORDING",
                "classification": "REVERSAL_WORDING",
                "status": "UNCLEAR",
                "channel": t["channel"],
                "source_page": t["source_page"],
            }
        )

    # Pre-parse dates once for O(1) lookup across reversal / pass-through / round-trip engines
    tx_date_map: Dict[str, Optional[date]] = {t["id"]: _parse_iso_date(t["date"]) for t in transactions}
    debits_list = [t for t in transactions if t["transaction_type"] == "DEBIT"]
    credits_list = [t for t in transactions if t["transaction_type"] == "CREDIT"]

    # Pattern-based reversals (same amount debit + credit within 3 days) — indexed by credit amount
    pattern_reversals: List[Dict[str, Any]] = []
    used_rev_ids = set()
    credits_by_amt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for cr_tx in credits_list:
        credits_by_amt[cr_tx["credit"]].append(cr_tx)

    for db_tx in debits_list:
        d_dt = tx_date_map.get(db_tx["id"])
        if not d_dt:
            continue
        for cr_tx in credits_by_amt.get(db_tx["debit"], ()):
            if cr_tx["id"] in used_rev_ids:
                continue
            c_dt = tx_date_map.get(cr_tx["id"])
            if c_dt and 0 <= (c_dt - d_dt).days <= 3:
                used_rev_ids.add(cr_tx["id"])
                cp_d = (db_tx["counterparty"] or "").upper()
                cp_c = (cr_tx["counterparty"] or "").upper()
                pattern_reversals.append(
                    {
                        "status": "POSSIBLE",
                        "debit": {"transaction_id": db_tx["id"], "date": db_tx["date"], "amount": db_tx["debit"], "type": "DEBIT"},
                        "credit": {"transaction_id": cr_tx["id"], "date": cr_tx["date"], "amount": cr_tx["credit"], "type": "CREDIT"},
                        "counterparty": db_tx["counterparty"] or cr_tx["counterparty"] or "UNKNOWN",
                        "same_counterparty": bool(cp_d and cp_d == cp_c),
                    }
                )
                break

    # ===== CASHFLOW & CONCENTRATION / PASS-THROUGH / ROUND-TRIP =====
    self_out_txs = [t for t in transactions if t["transaction_type"] == "DEBIT" and t["is_self_transfer"]]
    self_out_total = sum((_d(t["debit"], ZERO) or ZERO for t in self_out_txs), ZERO)
    cash_wdl_txs = [t for t in transactions if t["category"] == "CASH_WITHDRAWAL"]
    cash_wdl_total = sum((_d(t["debit"], ZERO) or ZERO for t in cash_wdl_txs), ZERO)

    all_amts = sorted(
        float(_d(t["credit"] if t["transaction_type"] == "CREDIT" else t["debit"], ZERO) or ZERO)
        for t in transactions
    )
    median_amt = Decimal(str(statistics.median(all_amts))) if all_amts else ZERO
    large_threshold = max(Decimal("50000.00"), (median_amt * Decimal("10")).quantize(Decimal("0.01")))
    large_txs_all = [
        {
            "transaction_id": t["id"],
            "date": t["date"],
            "amount": t["credit"] if t["transaction_type"] == "CREDIT" else t["debit"],
            "type": t["transaction_type"],
            "counterparty": t["counterparty"] or t["narration"][:40],
            "threshold": _fmt(large_threshold),
            "multiple_of_median": f"{((_d(t['credit'] if t['transaction_type'] == 'CREDIT' else t['debit'], ZERO) or ZERO) / median_amt):.2f}" if median_amt > ZERO else "0.00",
        }
        for t in transactions
        if (_d(t["credit"] if t["transaction_type"] == "CREDIT" else t["debit"], ZERO) or ZERO) >= large_threshold
    ]
    large_txs_all.sort(key=lambda x: _d(x["amount"], ZERO) or ZERO, reverse=True)

    ext_sources_amts = sorted(
        [
            sum((_d(t["credit"], ZERO) or ZERO for t in stxs), ZERO)
            for stxs in cr_by_source.values()
        ],
        reverse=True,
    )
    top_source_share_pct = _pct_str(ext_sources_amts[0], ext_inflow_total) if ext_sources_amts else "0.00"
    top3_source_share_pct = _pct_str(sum(ext_sources_amts[:3], ZERO), ext_inflow_total) if ext_sources_amts else "0.00"

    # Pass-through events with exclusive remaining-pool allocation — indexed by date
    pass_through_events: List[Dict[str, Any]] = []
    debit_remaining: Dict[str, Decimal] = {
        db["id"]: (_d(db["debit"], ZERO) or ZERO)
        for db in debits_list
    }
    debits_by_dt: Dict[date, List[Dict[str, Any]]] = defaultdict(list)
    for db in debits_list:
        dt_db = tx_date_map.get(db["id"])
        if dt_db:
            debits_by_dt[dt_db].append(db)

    for cr_tx in credits_list:
        if cr_tx["is_self_transfer"] or cr_tx["category"] == "REFUND_REVERSAL":
            continue
        c_amt = _d(cr_tx["credit"], ZERO) or ZERO
        c_dt = tx_date_map.get(cr_tx["id"])
        if c_amt < large_threshold or not c_dt:
            continue
        near_debits = [
            db
            for offset in (0, 1)
            for db in debits_by_dt.get(c_dt + timedelta(days=offset), ())
            if debit_remaining.get(db["id"], ZERO) > ZERO
        ]
        avail_sum = sum((debit_remaining[db["id"]] for db in near_debits), ZERO)
        if avail_sum >= c_amt * Decimal("0.80") and near_debits:
            to_allocate = c_amt
            alloc_ids: List[str] = []
            allocated_amt = ZERO
            for db in near_debits:
                if to_allocate <= ZERO:
                    break
                avail = debit_remaining[db["id"]]
                take = min(avail, to_allocate)
                if take > ZERO:
                    debit_remaining[db["id"]] = avail - take
                    allocated_amt += take
                    to_allocate -= take
                    alloc_ids.append(db["id"])
            pass_through_events.append(
                {
                    "credit": {"transaction_id": cr_tx["id"], "date": cr_tx["date"], "amount": cr_tx["credit"], "type": "CREDIT"},
                    "outflow_within_1_day": _fmt(allocated_amt),
                    "outflow_pct": _pct_str(allocated_amt, c_amt),
                    "debit_ids": alloc_ids[:20],
                }
            )

    # Round-trip events (debit then credit with same counterparty within 7 days) — indexed by counterparty
    round_trip_events: List[Dict[str, Any]] = []
    credits_by_cp: Dict[str, List[Tuple[Dict[str, Any], Optional[date], Decimal]]] = defaultdict(list)
    for cr_tx in credits_list:
        cp_c = (cr_tx["counterparty"] or "").strip().upper()
        if cp_c:
            credits_by_cp[cp_c].append((cr_tx, tx_date_map.get(cr_tx["id"]), _d(cr_tx["credit"], ZERO) or ZERO))

    for db_tx in debits_list:
        d_amt = _d(db_tx["debit"], ZERO) or ZERO
        d_dt = tx_date_map.get(db_tx["id"])
        cp_d = (db_tx["counterparty"] or "").strip().upper()
        if not d_dt or not cp_d or d_amt < Decimal("1000.00"):
            continue
        for cr_tx, c_dt, c_amt in credits_by_cp.get(cp_d, ()):
            if c_dt and 0 <= (c_dt - d_dt).days <= 7 and abs(c_amt - d_amt) <= max(Decimal("500.00"), d_amt * Decimal("0.20")):
                round_trip_events.append(
                    {
                        "counterparty": cp_d,
                        "out": {"transaction_id": db_tx["id"], "date": db_tx["date"], "amount": db_tx["debit"], "type": "DEBIT"},
                        "in": {"transaction_id": cr_tx["id"], "date": cr_tx["date"], "amount": cr_tx["credit"], "type": "CREDIT"},
                        "is_self": db_tx["is_self_transfer"] or cr_tx["is_self_transfer"],
                    }
                )
                break
        if len(round_trip_events) >= 20:
            break

    volume_changes: List[Dict[str, Any]] = []
    for i in range(1, len(monthly_list)):
        prev_m = monthly_list[i - 1]
        curr_m = monthly_list[i]
        pc = prev_m["transaction_count"]
        cc = curr_m["transaction_count"]
        if pc > 0:
            chg = ((cc - pc) / pc) * 100.0
            if abs(chg) >= 40.0:
                volume_changes.append(
                    {
                        "from": prev_m["month"],
                        "to": curr_m["month"],
                        "change_pct": f"{chg:.2f}",
                        "from_count": pc,
                        "to_count": cc,
                    }
                )

    monthly_cash_trend = [
        {"month": m["month"], "cash_withdrawals": m["cash_withdrawals"], "cash_deposits": m["cash_deposits"]}
        for m in monthly_list
    ]

    # ===== TAMPERING ANALYSIS (FCU PANEL) =====
    tampering_findings: List[Dict[str, Any]] = list(pdf_forensics.get("findings", []))
    combined_score = int(pdf_forensics.get("risk_score", 0))
    has_structural_or_visual = combined_score > 0 or bool(visual_anomalies)
    is_llm_or_ocr = ocr_result.get("extraction_mode") in ("hybrid_batched_text", "hybrid_text_and_vision", "vision_ocr")

    if chain_breaks:
        # If zero PDF structural/metadata/visual anomalies exist, math breaks alone
        # may stem from OCR/column-alignment or cross-page splits rather than PDF editing.
        if not has_structural_or_visual:
            pts = 22
            sev = "MEDIUM"
            desc = (
                f"{len(chain_breaks)} running balance discrepancy(ies) found, "
                "but PDF metadata, structure, fonts, and visual inspection show no signs of editing."
            )
        else:
            pts = min(45, 20 + len(chain_breaks) * 10)
            sev = "HIGH"
            desc = (
                "Extracted debit/credit amounts do not reconcile with consecutive printed balances. "
                "Altering amounts or balances without recomputing every subsequent row causes balance-chain breaks."
            )
        combined_score += pts
        tampering_findings.append(
            {
                "code": "MATHEMATICAL_BALANCE_MISMATCH",
                "severity": sev,
                "category": "MATHEMATICS",
                "title": f"{len(chain_breaks)} running balance equation break(s)",
                "description": desc,
                "points": pts,
                "page": chain_breaks[0]["page"],
                "evidence": {"breaks": chain_breaks[:8]},
            }
        )

    if not eq_check_passed or not open_first_passed:
        pts_sum = 10 if not has_structural_or_visual else 25
        combined_score += pts_sum
        tampering_findings.append(
            {
                "code": "SUMMARY_TOTALS_MISMATCH",
                "severity": "MEDIUM" if pts_sum < 20 else "HIGH",
                "category": "MATHEMATICS",
                "title": "Opening/closing summary does not reconcile with transactions",
                "description": "Printed summary totals or opening/closing balances conflict with the sum of extracted transactions.",
                "points": pts_sum,
                "page": 1,
                "evidence": {
                    "opening": _fmt(opening_bal),
                    "closing": _fmt(closing_bal),
                    "computed_closing": _fmt(computed_closing),
                },
            }
        )

    if visual_anomalies:
        max_vscore = max(v["visual_risk_score"] for v in visual_anomalies)
        pts = min(35, max(15, int(max_vscore * 0.5)))
        combined_score += pts
        tampering_findings.append(
            {
                "code": "AI_VISUAL_ANOMALIES",
                "severity": "HIGH" if max_vscore >= 60 else "MEDIUM",
                "category": "VISUAL_AI",
                "title": f"ChatGPT Vision flagged visual anomalies on {len(visual_anomalies)} page(s)",
                "description": "; ".join(
                    obs for v in visual_anomalies[:3] for obs in v.get("observations", [])[:2]
                ) or "Visual font, alignment, or patch irregularities detected.",
                "points": pts,
                "page": visual_anomalies[0]["page"],
                "evidence": {"pages": visual_anomalies[:5]},
            }
        )

    final_risk_score = min(100, combined_score)
    tampering_verdict = (
        "LIKELY_EDITED" if final_risk_score >= 45 else ("SUSPICIOUS" if final_risk_score >= 18 else "AUTHENTIC")
    )
    # Never equate parser-only math breaks with proven document modification unless structural/visual corroboration exists
    if not has_structural_or_visual and (chain_breaks or not eq_check_passed or not open_first_passed):
        evidence_verdict = "INCONCLUSIVE"
    elif tampering_verdict == "AUTHENTIC":
        evidence_verdict = "NO_TAMPERING_INDICATORS_DETECTED"
    elif tampering_verdict == "SUSPICIOUS":
        evidence_verdict = "SUSPICIOUS"
    else:
        evidence_verdict = "LIKELY_MODIFIED"

    if tampering_verdict == "AUTHENTIC":
        tampering_summary = (
            "No signs of PDF editing or tampering were detected. Metadata, font structure, "
            "ChatGPT visual inspection, and mathematical balance reconciliation all appear consistent."
        )
    elif tampering_verdict == "SUSPICIOUS":
        tampering_summary = (
            f"Suspicious indicators detected (risk score {final_risk_score}/100). "
            "Review the flagged metadata, structural, or reconciliation findings before trusting this PDF."
        )
    else:
        tampering_summary = (
            f"High likelihood that this PDF was edited or tampered with (risk score {final_risk_score}/100). "
            "Multiple structural, visual, or mathematical integrity anomalies were found."
        )

    tampering_analysis = {
        "verdict": tampering_verdict,
        "evidence_verdict": evidence_verdict,
        "is_edited_or_suspicious": tampering_verdict != "AUTHENTIC",
        "risk_score": final_risk_score,
        "summary": tampering_summary,
        "checks_performed": [
            "pdf_metadata_and_creator_tools",
            "pdf_incremental_updates_and_eof",
            "embedded_font_consistency",
            "overlay_whiteout_and_annotations",
            "mathematical_balance_reconciliation",
            "visual_ai_inspection" if visual_anomalies or ocr_pages_list else "digital_structural_inspection",
        ],
        "pages_inspected": pdf_forensics["page_count"],
        "pillars": {
            "metadata_and_creator": {
                "status": "FAIL" if any(f["category"] == "METADATA" and f["severity"] == "HIGH" for f in tampering_findings)
                else ("WARN" if any(f["category"] == "METADATA" for f in tampering_findings) else "PASS"),
                "creator": pdf_forensics["metadata"].get("creator"),
                "producer": pdf_forensics["metadata"].get("producer"),
                "creation_date": pdf_forensics["metadata"].get("creation_date"),
                "mod_date": pdf_forensics["metadata"].get("mod_date"),
                "has_digital_signature": pdf_forensics.get("has_digital_signature", False),
            },
            "structure_and_fonts": {
                "status": "FAIL" if any(f["category"] in ("STRUCTURE", "FONTS") and f["severity"] == "HIGH" for f in tampering_findings)
                else ("WARN" if any(f["category"] in ("STRUCTURE", "FONTS") for f in tampering_findings) else "PASS"),
                "eof_count": pdf_forensics.get("eof_count", 1),
                "page_composition": pdf_forensics.get("page_composition", {}),
            },
            "mathematical_reconciliation": {
                "status": "PASS" if (not chain_breaks and eq_check_passed and open_first_passed) else "FAIL",
                "balance_links_checked": links_checked,
                "balance_chain_breaks": len(chain_breaks),
                "reconciled": reconciled,
            },
            "openai_visual_inspection": {
                "status": "FAIL" if any(v["visual_risk_score"] >= 60 for v in visual_anomalies)
                else ("WARN" if visual_anomalies else "PASS"),
                "pages_flagged": len(visual_anomalies),
                "max_visual_risk_score": max(visual_scores) if visual_scores else 0,
            },
        },
        "findings": tampering_findings,
    }

    # ===== UNIFIED RISK INDICATORS =====
    risk_indicators: List[Dict[str, Any]] = []
    if tampering_verdict != "AUTHENTIC":
        risk_indicators.append(
            {
                "code": "PDF_TAMPERING_RISK",
                "severity": "HIGH" if tampering_verdict == "LIKELY_EDITED" else "MEDIUM",
                "title": f"Document authenticity: {tampering_verdict.replace('_', ' ')}",
                "description": tampering_summary,
                "evidence": [{"code": f["code"], "severity": f["severity"], "page": f.get("page"), "title": f["title"]} for f in tampering_findings[:8]],
                "confidence": min(0.99, round(final_risk_score / 100.0, 2)),
                "limitations": ["Forensic indicators reflect structural, visual, and mathematical anomalies detected in the uploaded PDF."],
            }
        )
    if bounce_txs:
        risk_indicators.append(
            {
                "code": "PAYMENT_RETURN_EVIDENCE",
                "severity": "HIGH",
                "title": "Returned payments / return charges",
                "description": (
                    f"{len(incidents)} bounce/return incident(s) detected "
                    f"({len(charge_only_txs)} return charge(s) totalling {_fmt(bounce_total)}"
                    + (f", returned amount evidence {_fmt(returned_payment_total)}" if returned_payment_total is not None else "")
                    + ")."
                ),
                "evidence": [
                    {
                        "incident_id": i["incident_id"],
                        "classification": i["classification"],
                        "reference": i["reference"],
                        "date": i["date"],
                        "direction": i["direction"],
                        "charges_total": i["charges_total"],
                        "returned_amount": i["returned_amount"],
                    }
                    for i in incidents[:10]
                ],
                "confidence": 0.9,
                "limitations": [],
            }
        )
    if neg_days > 0:
        risk_indicators.append(
            {
                "code": "NEGATIVE_BALANCE_DAYS",
                "severity": "MEDIUM",
                "title": "Overdrawn / negative balance days",
                "description": f"Account closed below zero on {neg_days} day(s), first on {first_neg}.",
                "evidence": [],
                "confidence": 0.9,
                "limitations": [],
            }
        )
    if eod_balances and (low_1k_days / len(eod_balances)) >= 0.25:
        risk_indicators.append(
            {
                "code": "LOW_BALANCE_FREQUENCY",
                "severity": "MEDIUM",
                "title": "Frequent low balances",
                "description": f"End-of-day balance was below 1,000.00 on {low_1k_days} of {len(eod_balances)} days ({_pct_str(Decimal(low_1k_days), Decimal(len(eod_balances)))}%).",
                "evidence": [],
                "confidence": 0.85,
                "limitations": [],
            }
        )
    deficit_months = [m["month"] for m in monthly_list if (_d(m["net_cash_flow"], ZERO) or ZERO) < ZERO]
    surplus_months = [m["month"] for m in monthly_list if (_d(m["net_cash_flow"], ZERO) or ZERO) > ZERO]
    if monthly_list and len(deficit_months) > len(surplus_months):
        risk_indicators.append(
            {
                "code": "FREQUENT_MONTHLY_DEFICITS",
                "severity": "MEDIUM",
                "title": "Outflows exceed inflows in most months",
                "description": f"{len(deficit_months)} of {len(monthly_list)} month(s) recorded negative net cash flow.",
                "evidence": [],
                "confidence": 0.85,
                "limitations": [],
            }
        )
    if pass_through_events:
        risk_indicators.append(
            {
                "code": "PASS_THROUGH_ACTIVITY",
                "severity": "MEDIUM",
                "title": "Large inflows moved out quickly",
                "description": f"{len(pass_through_events)} large inflow(s) saw >=80% outflow within 1 day.",
                "evidence": pass_through_events[:5],
                "confidence": 0.75,
                "limitations": [],
            }
        )
    if pattern_reversals:
        risk_indicators.append(
            {
                "code": "POSSIBLE_REVERSED_PAYMENTS",
                "severity": "LOW",
                "title": "Possible reversed or failed payments",
                "description": f"{len(pattern_reversals)} matching debit/credit reversal pair(s) detected within 3 days.",
                "evidence": pattern_reversals[:5],
                "confidence": 0.65,
                "limitations": [],
            }
        )
    if large_txs_all:
        risk_indicators.append(
            {
                "code": "LARGE_TRANSACTIONS",
                "severity": "INFO",
                "title": "Transactions much larger than usual",
                "description": f"{len(large_txs_all)} transaction(s) >= {_fmt(large_threshold)} detected.",
                "evidence": large_txs_all[:5],
                "confidence": 0.9,
                "limitations": [],
            }
        )
    if volume_changes:
        risk_indicators.append(
            {
                "code": "TRANSACTION_VOLUME_CHANGE",
                "severity": "INFO",
                "title": "Sharp change in transaction volume",
                "description": f"{len(volume_changes)} sharp month-over-month transaction count change(s) (>=40%) detected.",
                "evidence": volume_changes[:5],
                "confidence": 0.85,
                "limitations": [],
            }
        )
    if bank_metadata_conflict:
        risk_indicators.append(
            {
                "code": "BANK_METADATA_CONFLICT",
                "severity": "MEDIUM",
                "title": "Conflicting bank identification metadata",
                "description": bank_conflict_reason or "Conflicting bank name and IFSC signals detected in statement metadata.",
                "evidence": [
                    {
                        "bank_name": bank_name,
                        "bank_code": bank_code,
                        "ifsc": merged_header.get("ifsc"),
                    }
                ],
                "confidence": 0.55,
                "limitations": ["Review issuing bank name and home branch IFSC against the original statement header."],
            }
        )
    if dup_groups_filtered:
        risk_indicators.append(
            {
                "code": "DUPLICATE_LOOKING_TRANSACTIONS",
                "severity": "INFO",
                "title": "Duplicate-looking transactions",
                "description": f"{len(dup_groups_filtered)} group(s) share identical date, amount, and narration.",
                "evidence": [],
                "confidence": 0.8,
                "limitations": [],
            }
        )

    indicator_counts = Counter(r["severity"] for r in risk_indicators)
    overall_status = (
        "SUSPICIOUS"
        if tampering_verdict != "AUTHENTIC"
        else ("VERIFIED" if reconciled else "DISCREPANCY")
    )

    general_docs = [
        {"page": p.get("page_number"), **(p.get("general_document_data") or {})}
        for p in pages
        if p.get("general_document_data") and (
            p["general_document_data"].get("summary") or p["general_document_data"].get("key_fields")
        )
    ]

    basis_counts = Counter(t["category_basis"] for t in transactions)
    flag_counts = Counter(fl for t in transactions for fl in t.get("flags", []))
    categorized_count = sum(1 for t in transactions if t["category"] != "OTHER")
    abb_info = analyze_average_bank_balance(eod_series, tx_by_date, monthly_list)

    gw_summary: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"credits": ZERO, "credit_count": 0, "debits": ZERO, "debit_count": 0})
    for t in transactions:
        gw = t.get("payment_gateway")
        if gw:
            if t["transaction_type"] == "CREDIT":
                gw_summary[gw]["credits"] += _d(t["credit"], ZERO) or ZERO
                gw_summary[gw]["credit_count"] += 1
            else:
                gw_summary[gw]["debits"] += _d(t["debit"], ZERO) or ZERO
                gw_summary[gw]["debit_count"] += 1
    payment_gateway_breakdown = {
        k: {
            "credits": _fmt(v["credits"]),
            "credit_count": v["credit_count"],
            "debits": _fmt(v["debits"]),
            "debit_count": v["debit_count"],
        }
        for k, v in sorted(gw_summary.items())
    }

    extraction_status = (
        "FAILED" if not transactions
        else ("PARTIAL" if len(chain_breaks) > 0 else "COMPLETE")
    )
    reconciliation_status = "VERIFIED" if reconciled else "DISCREPANCY"
    authenticity_status = tampering_verdict
    needs_review_items = [
        {"id": t["id"], "date": t["date"], "narration": t["narration"], "amount": t["credit"] if t["transaction_type"] == "CREDIT" else t["debit"], "type": t["transaction_type"], "category": t["category"], "confidence": t["category_confidence"]}
        for t in transactions if t.get("needs_review")
    ]

    # Additional aggregate reconciliation checks (monthly & category totals)
    sum_monthly_cr = sum((_d(m["total_credits"], ZERO) or ZERO for m in monthly_list), ZERO)
    sum_monthly_db = sum((_d(m["total_debits"], ZERO) or ZERO for m in monthly_list), ZERO)
    monthly_reconciles = abs(sum_monthly_cr - total_credits) <= TOLERANCE and abs(sum_monthly_db - total_debits) <= TOLERANCE
    sum_cat_debits = sum((_d(c["amount"], ZERO) or ZERO for c in categories_list), ZERO)
    cat_debits_reconcile = abs(sum_cat_debits - total_debits) <= TOLERANCE
    checks.extend(
        [
            {
                "name": "monthly_totals_equal_statement_totals",
                "status": "PASSED" if monthly_reconciles else "FAILED",
                "passed": monthly_reconciles,
                "expected": {"credits": _fmt(total_credits), "debits": _fmt(total_debits)},
                "actual": {"credits": _fmt(sum_monthly_cr), "debits": _fmt(sum_monthly_db)},
                "message": "",
            },
            {
                "name": "expense_categories_reconcile_with_total_debits",
                "status": "PASSED" if cat_debits_reconcile else "FAILED",
                "passed": cat_debits_reconcile,
                "expected": _fmt(total_debits),
                "actual": _fmt(sum_cat_debits),
                "message": "",
            },
        ]
    )

    cat_coverage_pct = round((categorized_count / len(transactions) * 100.0), 1) if transactions else 0.0
    if extraction_status == "FAILED" or (transactions and len(transactions) >= 20 and cat_coverage_pct < 25.0):
        bounce_status = "INSUFFICIENT_EVIDENCE"
    elif bounce_txs:
        bounce_status = "CONFIRMED_BOUNCES"
    else:
        bounce_status = "NO_BOUNCES_OBSERVED"

    blocking_gates: List[str] = []
    if not transactions:
        blocking_gates.append("MISSING_TRANSACTIONS")
    if len(chain_breaks) > 0:
        blocking_gates.append("UNRESOLVED_BALANCE_CHAIN_BREAKS")
    if printed_debits is not None and abs(printed_debits - total_debits) > TOLERANCE:
        blocking_gates.append("PRINTED_DEBIT_TOTAL_MISMATCH")
    if printed_credits is not None and abs(printed_credits - total_credits) > TOLERANCE:
        blocking_gates.append("PRINTED_CREDIT_TOTAL_MISMATCH")
    if bounce_status == "INSUFFICIENT_EVIDENCE":
        blocking_gates.append("INSUFFICIENT_BOUNCE_COVERAGE")
    if bank_metadata_conflict:
        blocking_gates.append("BANK_METADATA_CONFLICT")

    chain_break_rate = len(chain_breaks) / max(1, links_checked)
    severe_chain_failure = (len(chain_breaks) >= 3 and chain_break_rate > 0.15)
    counts_ok = (
        (printed_debit_cnt is None or printed_debit_cnt == debit_count)
        and (printed_credit_cnt is None or printed_credit_cnt == credit_count)
    )
    totals_ok = (
        (printed_debits is None or abs(printed_debits - total_debits) <= TOLERANCE)
        and (printed_credits is None or abs(printed_credits - total_credits) <= TOLERANCE)
    )
    validation_completeness = (
        "FULL"
        if (printed_open is not None and printed_close is not None and counts_ok and totals_ok and not chain_breaks)
        else ("INCOMPLETE" if (not counts_ok or not totals_ok or chain_breaks) else "CHAIN_ONLY")
    )

    balance_blocked = (not eod_series) or severe_chain_failure
    emi_blocked = severe_chain_failure or (not reconciled and links_checked > 0 and len(chain_breaks) >= 3)

    readiness = {
        "salary_analysis": "READY" if salary_info.get("underwriting_status") in ("SALARY_CONFIRMED", "SALARY_PROBABLE", "RECURRING_INCOME_UNVERIFIED") else "LIMITED_EVIDENCE",
        "bounce_analysis": "READY" if bounce_status != "INSUFFICIENT_EVIDENCE" else "BLOCKED",
        "balance_analysis": "BLOCKED" if balance_blocked else ("READY" if (eod_series and not chain_breaks) else "DEGRADED"),
        "emi_analysis": "BLOCKED" if emi_blocked else "READY",
        "reconciliation": "READY" if reconciled else "BLOCKED",
        "overall_underwriting_ready": len(blocking_gates) == 0 and reconciled and not balance_blocked and not emi_blocked,
        "blocking_gates": blocking_gates,
    }

    mandate_analysis_obj = {
        "successful_nach_count": len(successful_nach_txs),
        "successful_nach_total": _fmt(successful_nach_total),
        "gst_on_return_count": len(gst_return_txs),
        "gst_on_return_total": _fmt(gst_return_total),
        "mandate_registration_count": len(mandate_reg_txs),
        "return_charge_count": len(charge_only_txs),
        "return_charges_total": _fmt(bounce_total),
        "distinct_return_references": distinct_ret_refs,
        "distinct_return_reference_count": len(distinct_ret_refs),
        "confirmed_failed_mandate_count": len(incidents),
        "probable_failed_mandate_count": len(pattern_reversals),
        "unclear_return_count": len(unclear_events),
        "cheque_return_count": cheque_ret_count,
        "confirmed_returned_payment_amount": _fmt(returned_payment_total) if returned_payment_total is not None else None,
        "last_observed_bounce_date": last_bounce_date,
        "month_wise_bounce_history": dict(sorted(events_by_month.items())),
        "lender_wise_return_history": dict(sorted(lender_return_hist.items())),
        "bounce_status": bounce_status,
    }

    underwriting_summary_obj = {
        "bank_name": bank_name,
        "bank_code": bank_code,
        "ifsc": merged_header.get("ifsc"),
        "verification_strength": verification_strength,
        "underwriting_ready": readiness["overall_underwriting_ready"],
        "salary_status": salary_info.get("underwriting_status"),
        "confirmed_salary_monthly_median": salary_info["confirmed_salary"]["monthly_median"] if salary_info.get("confirmed_salary") else None,
        "probable_salary_monthly_median": salary_info["probable_salary"]["monthly_median"] if salary_info.get("probable_salary") else None,
        "eligible_monthly_income": _fmt(est_monthly_income),
        "verified_lender_monthly_emi": _fmt(verified_lender_monthly_emi),
        "estimated_monthly_emi": _fmt(est_monthly_emi),
        "verified_lender_foir_pct": verified_lender_foir_pct,
        "foir_pct": foir_pct,
        "bounce_status": bounce_status,
        "confirmed_bounce_count": len(incidents),
        "return_charges_total": _fmt(bounce_total),
        "distinct_return_reference_count": len(distinct_ret_refs),
        "successful_nach_count": len(successful_nach_txs),
        "average_daily_balance": _fmt(adb),
        "abb_5_10_15_20_25": abb_info.get("abb_5_10_15_20_25"),
        "authenticity_verdict": evidence_verdict,
    }

    report: Dict[str, Any] = {
        "report_id": report_id,
        "schema_version": SCHEMA_VERSION,
        "rules_version": RULES_VERSION,
        "engine_version": "2.0.0",
        "generated_at": now.isoformat(timespec="seconds"),
        "status": overall_status,
        "extraction_status": extraction_status,
        "reconciliation_status": reconciliation_status,
        "verification_strength": verification_strength,
        "authenticity_status": authenticity_status,
        "readiness": readiness,
        "underwriting_summary": underwriting_summary_obj,
        "source_sha256": sha256,
        "tampering_analysis": tampering_analysis,
        "metadata": {
            "filename": filename,
            "document_type": "BANK_STATEMENT" if is_bank_statement else "GENERAL_DOCUMENT",
            "schema_version": SCHEMA_VERSION,
            "rules_version": RULES_VERSION,
            "document_intelligence": ocr_result.get("document_intelligence", {}),
            "layout_meta": ocr_result.get("layout_meta", {}),
            "bank_name": bank_name,
            "bank_code": bank_code,
            "bank_detection_method": bank_detection_method,
            "ifsc": merged_header.get("ifsc"),
            "branch": merged_header.get("branch"),
            "account_holder_name": account_holder,
            "account_number_masked": merged_header.get("account_number_masked"),
            "account_type": merged_header.get("account_type") or "SAVINGS",
            "currency": currency,
            "period_start": period_start,
            "period_end": period_end,
            "page_count": pdf_forensics["page_count"],
            "extraction_method": ocr_result.get("extraction_mode", "fast_digital_table"),
            "ocr_model": ocr_result.get("model_used"),
            "ocr_pages": ocr_pages_list,
            "digital_pages_count": ocr_result.get("digital_pages_count", 0),
            "scanned_pages_count": ocr_result.get("scanned_pages_count", len(ocr_pages_list)),
            "api_calls_made": ocr_result.get("api_calls_made", 0),
            "cache_hit": ocr_result.get("cache_hit", False),
            "parser": "openai_hybrid",
            "reverse_chronological": reverse_chronological,
            "token_usage": ocr_result.get("token_usage", {}),
            "field_evidence": metadata_field_evidence,
            "printed_summary": {
                "opening_balance": _fmt(printed_open),
                "closing_balance": _fmt(printed_close),
                "total_debits": _fmt(printed_debits),
                "total_credits": _fmt(printed_credits),
                "debit_count": printed_debit_cnt,
                "credit_count": printed_credit_cnt,
                "pages": {},
            },
        },
        "summary": {
            "bank_name": bank_name,
            "period_start": period_start,
            "period_end": period_end,
            "opening_balance": _fmt(opening_bal),
            "closing_balance": _fmt(closing_bal),
            "total_credits": _fmt(total_credits),
            "total_debits": _fmt(total_debits),
            "net_cash_flow": _fmt(net_cash_flow),
            "transaction_count": len(transactions),
            "months_covered": months_covered,
        },
        "overview": {
            "bank_name": bank_name,
            "account_number_masked": merged_header.get("account_number_masked"),
            "account_type": merged_header.get("account_type") or "SAVINGS",
            "period_start": period_start,
            "period_end": period_end,
            "period_source": "statement" if merged_header.get("period_start") else "transactions",
            "first_transaction_date": first_tx_date,
            "last_transaction_date": last_tx_date,
            "months_covered": months_covered,
            "calendar_months": len(monthly_list),
            "transaction_count": len(transactions),
            "credit_count": credit_count,
            "debit_count": debit_count,
            "opening_balance": _fmt(opening_bal),
            "opening_balance_source": opening_source,
            "closing_balance": _fmt(closing_bal),
            "closing_balance_source": closing_source,
            "total_credits": _fmt(total_credits),
            "total_debits": _fmt(total_debits),
            "net_cash_flow": _fmt(net_cash_flow),
            "average_daily_balance": _fmt(adb),
            "average_daily_balance_estimate": _fmt(adb),
            "min_observed_balance": _fmt(min_obs_bal),
            "max_observed_balance": _fmt(max_obs_bal),
            "reconciliation_status": reconciliation_status,
            "extraction_status": extraction_status,
            "authenticity_status": authenticity_status,
            "indicator_counts": {
                "HIGH": indicator_counts.get("HIGH", 0),
                "MEDIUM": indicator_counts.get("MEDIUM", 0),
                "LOW": indicator_counts.get("LOW", 0),
                "INFO": indicator_counts.get("INFO", 0),
            },
        },
        "validation": {
            "status": "REQUIRES_REVIEW" if bank_metadata_conflict else ("VERIFIED" if reconciled else "FAILED"),
            "reconciled": reconciled,
            "verification_strength": verification_strength,
            "opening_balance": _fmt(opening_bal),
            "opening_balance_source": opening_source,
            "closing_balance": _fmt(closing_bal),
            "closing_balance_source": closing_source,
            "computed_closing_balance": _fmt(computed_closing),
            "balance_links_checked": links_checked,
            "balance_chain_breaks": len(chain_breaks),
            "completeness": validation_completeness,
            "checks": checks,
            "issues": validation_issues,
        },
        "monthly": monthly_list,
        "balances": {
            "available": len(eod_series) > 0,
            "reliable": len(chain_breaks) == 0,
            "basis": "Printed running balances (end of day), carried forward on days without transactions",
            "reliability_note": None if not chain_breaks else f"{len(chain_breaks)} running balance break(s) detected.",
            "days_tracked": len(eod_series),
            "days_with_transactions": len(tx_by_date),
            "average_daily_balance": None if balance_blocked else _fmt(adb),
            "min_eod_balance": min_eod_entry["balance"] if min_eod_entry else None,
            "min_eod_date": min_eod_entry["date"] if min_eod_entry else None,
            "max_eod_balance": max_eod_entry["balance"] if max_eod_entry else None,
            "max_eod_date": max_eod_entry["date"] if max_eod_entry else None,
            "min_observed_balance": _fmt(min_obs_bal),
            "max_observed_balance": _fmt(max_obs_bal),
            "low_balance_threshold": "1000.00",
            "days_below_low_threshold": low_1k_days,
            "pct_days_below_low_threshold": _pct_str(Decimal(low_1k_days), Decimal(len(eod_balances))) if eod_balances else "0.00",
            "secondary_threshold": "10000.00",
            "days_below_secondary_threshold": low_10k_days,
            "pct_days_below_secondary_threshold": _pct_str(Decimal(low_10k_days), Decimal(len(eod_balances))) if eod_balances else "0.00",
            "negative_balance_days": neg_days,
            "first_negative_date": first_neg,
            **abb_info,
            "eod_series": eod_series,
        },
        "income": {
            "total_credits": _fmt(total_credits),
            "credit_count": credit_count,
            "gross_monthly_credit": _fmt(total_credits / months_div),
            "external_inflow_total": _fmt(ext_inflow_total),
            "earned_inflow_total": _fmt(earned_inflow_total),
            "average_monthly_external_inflow": _fmt(avg_monthly_ext_inflow),
            "eligible_monthly_income": _fmt(est_monthly_income),
            "estimated_monthly_income": _fmt(est_monthly_income),
            "estimated_monthly_income_basis": est_income_basis,
            "income_stability": {
                "cv_pct": inc_cv,
                "label": stability_label,
                "months_used": len(income_series),
            },
            "self_transfers_in": self_in_bucket,
            "refunds_reversals": refund_bucket,
            "loan_disbursals": loan_disb_bucket,
            "gateway_inflows": gateway_in_bucket,
            "investment_income": inv_in_bucket,
            "interest": int_bucket,
            "pension": pension_bucket,
            "cash_deposits": cash_dep_bucket,
            "salary_like": salary_info,
            "recurring_credits": recurring_credits,
            "top_income_sources": top_income_sources,
        },
        "expenses": {
            "total_debits": _fmt(total_debits),
            "debit_count": debit_count,
            "average_monthly_debits": _fmt(total_debits / months_div),
            "categories": categories_list,
            "top_destinations": top_destinations,
            "outflow_modes": outflow_modes,
            "inflow_modes": inflow_modes,
            "payment_gateways": payment_gateway_breakdown,
            "largest_debits": largest_debits,
            "insights": (
                [f"Largest outflow category: {categories_list[0]['label']} ({categories_list[0]['pct_of_debits']}% of debits)."]
                if categories_list
                else []
            ),
        },
        "emi": {
            "emi_detected": len(recurring_obligations) > 0,
            "recurring_obligations": recurring_obligations,
            "verified_lender_obligations": verified_lender_obligations,
            "processor_collected_obligations": processor_collected_obligations,
            "other_repayment_debits": other_repayment_debits,
            "active_recurring_loan_count": len(recurring_obligations),
            "verified_lender_loan_count": len(verified_lender_obligations),
            "processor_mandate_count": len(processor_collected_obligations),
            "estimated_monthly_emi": None if emi_blocked else _fmt(est_monthly_emi),
            "verified_lender_monthly_emi": None if emi_blocked else _fmt(verified_lender_monthly_emi),
            "processor_mandate_monthly_emi": None if emi_blocked else _fmt(processor_mandate_monthly_emi),
            "monthly_emi_status": "BLOCKED_UNRECONCILED" if emi_blocked else ("DETECTED" if recurring_obligations else "NONE_DETECTED"),
            "estimated_emi_to_income_pct": None if emi_blocked else foir_pct,
            "foir_pct": None if emi_blocked else foir_pct,
            "verified_lender_foir_pct": None if emi_blocked else verified_lender_foir_pct,
            "monthly_foir": [] if emi_blocked else monthly_foir,
            "foir_status": (
                "BLOCKED_UNRECONCILED" if emi_blocked
                else (
                    "CALCULATED" if foir_pct is not None
                    else ("INSUFFICIENT_DATA" if est_monthly_income <= ZERO else "NO_RECURRING_EMI_DETECTED")
                )
            ),
            "foir_probable_only_pct": foir_probable_pct,
            "foir_confidence": 0.75 if recurring_obligations else (0.35 if other_repayment_debits else None),
            "foir_income_used": _fmt(est_monthly_income),
            "foir_income_basis": est_income_basis,
            "foir_notes": [
                "FOIR = estimated monthly EMI ÷ estimated monthly income × 100.",
                "Only debits from this account are visible; obligations paid from other accounts are not included.",
            ],
            "recurring_loan_obligation_count": len(recurring_obligations),
            "loan_repayment_debits": {"count": len(emi_txs), "amount": _fmt(emi_total)},
            "unspecified_auto_debits": {"count": len(unspec_nach_txs), "amount": _fmt(unspec_nach_total)},
            "credit_card_payments": {"count": len(cc_txs), "amount": _fmt(cc_total)},
            "total_repayment_debits": _fmt(total_repayment_debits),
            "note": "Obligations are estimated from recurring debits only. They are indicative and not verified loan liabilities.",
        },
        "bounces": {
            "incidents": incidents,
            "confirmed_incident_count": len(incidents),
            "rejected_instrument_count": len(rejected_inst_txs),
            "charge_only_incident_count": len(charge_only_txs),
            "deposited_instrument_return_count": sum(1 for t, _ in rejected_inst_txs if t["transaction_type"] == "CREDIT"),
            "deposited_instrument_return_amount": _fmt(
                sum((_d(t["credit"], ZERO) or ZERO for t, _ in rejected_inst_txs if t["transaction_type"] == "CREDIT"), ZERO)
            ),
            "outgoing_payment_return_count": sum(1 for t, _ in rejected_inst_txs if t["transaction_type"] == "DEBIT"),
            "outgoing_payment_return_amount": _fmt(
                sum((_d(t["debit"], ZERO) or ZERO for t, _ in rejected_inst_txs if t["transaction_type"] == "DEBIT"), ZERO)
            ),
            "incident_dates": sorted({i["date"] for i in incidents if i["date"]}),
            "nach_ecs_return_count": nach_ret_count,
            "cheque_return_count": cheque_ret_count,
            "returned_payment_amount": _fmt(returned_payment_total) if returned_payment_total is not None else None,
            "returned_payment_count": len(returned_amt_values),
            "confirmed_event_count": len(confirmed_events),
            "confirmed_events": confirmed_events,
            "return_charge_count": len(charge_only_txs),
            "return_charges_total": _fmt(bounce_total),
            "nach_ecs_related_count": nach_ret_count,
            "classification_counts": dict(bounce_classification_counts),
            "distinct_return_references": distinct_ret_refs,
            "distinct_return_reference_count": len(distinct_ret_refs),
            "bounce_status": bounce_status,
            "gst_on_return_count": len(gst_return_txs),
            "last_observed_bounce_date": last_bounce_date,
            "lender_wise_return_history": dict(sorted(lender_return_hist.items())),
            "unclear_events": unclear_events,
            "unclear_count": len(unclear_events),
            "pattern_based_reversals": pattern_reversals,
            "pattern_based_count": len(pattern_reversals),
            "events_by_month": dict(sorted(events_by_month.items())),
            "note": "Incidents classify ACH/NACH/ECS/Cheque returns, return charges, mandate failures, and insufficient-fund events; UPIOR reversals are isolated in unclear_events.",
        },
        "cashflow": {
            "credit_to_debit_ratio": f"{(total_credits / total_debits):.2f}" if total_debits > ZERO else "0.00",
            "net_cash_flow": _fmt(net_cash_flow),
            "surplus_months": surplus_months,
            "deficit_months": deficit_months,
            "large_transactions": large_txs_all[:25],
            "large_transaction_count": len(large_txs_all),
            "top_source_share_pct": top_source_share_pct,
            "top3_source_share_pct": top3_source_share_pct,
            "self_transfer_in": _fmt(self_in_bucket["amount"] if isinstance(self_in_bucket["amount"], Decimal) else _d(self_in_bucket["amount"], ZERO)),
            "self_transfer_in_pct": self_in_bucket["pct_of_credits"],
            "self_transfer_out": _fmt(self_out_total),
            "self_transfer_out_pct": _pct_str(self_out_total, total_debits),
            "cash_withdrawals": _fmt(cash_wdl_total),
            "cash_withdrawal_pct_of_debits": _pct_str(cash_wdl_total, total_debits),
            "cash_withdrawal_count": len(cash_wdl_txs),
            "cash_deposits": cash_dep_bucket["amount"],
            "cash_deposit_pct_of_credits": cash_dep_bucket["pct_of_credits"],
            "cash_deposit_count": cash_dep_bucket["count"],
            "pass_through_events": pass_through_events[:20],
            "pass_through_count": len(pass_through_events),
            "round_trip_events": round_trip_events[:20],
            "round_trip_count": len(round_trip_events),
            "volume_changes": volume_changes,
            "monthly_cash_trend": monthly_cash_trend,
        },
        "risk_indicators": risk_indicators,
        "data_quality": {
            "extraction_confidence": "HIGH" if transactions and not chain_breaks else ("MEDIUM" if transactions else "LOW"),
            "page_count": pdf_forensics["page_count"],
            "pages_with_transactions": len({t["source_page"] for t in transactions}),
            "ocr_pages": ocr_pages_list,
            "unreadable_pages": [],
            "table_pages_without_rows": [],
            "extraction_method": ocr_result.get("extraction_mode", "fast_digital_table"),
            "parser": "openai_hybrid",
            "table_columns": ["date", "reference_number", "narration", "debit", "credit", "balance"],
            "layout_inferred": True,
            "row_segmentation": {"word_table_parser": len({t["source_page"] for t in transactions})},
            "rows_read": len(transactions),
            "rows_without_amount": 0,
            "transactions": len(transactions),
            "balance_links_checked": links_checked,
            "balance_chain_breaks": len(chain_breaks),
            "transactions_without_balance": sum(1 for t in transactions if t["balance"] is None),
            "direction_inferred": 0,
            "reordered_within_day": 0,
            "categorized_pct": round((categorized_count / len(transactions) * 100.0), 1) if transactions else 0.0,
            "low_confidence_categories": sum(1 for t in transactions if t["category_confidence"] <= 0.5),
            "needs_review_count": len(needs_review_items),
            "human_review_queue": needs_review_items[:50],
            "category_basis_counts": dict(basis_counts),
            "channel_only_categories": basis_counts.get("CHANNEL_ONLY", 0),
            "transaction_flags": dict(flag_counts),
        },
        "limitations": [
            "This analysis is generated automatically from the uploaded bank statement only. It is not issued or endorsed by any bank and does not replace independent verification.",
            "Counterparty names are read from transaction narrations on a best-effort basis; banks often truncate them.",
            "Categories come from deterministic narration rules and are indicative, with a confidence per transaction.",
            "Salary-like income, recurring inflows and EMI obligations are estimates from transaction patterns, not verified income or loan liabilities.",
            "Tampering indicators highlight metadata, structural, font, visual, and mathematical anomalies and do not constitute legal proof.",
        ],
        "salary_analysis": salary_info,
        "mandate_analysis": mandate_analysis_obj,
        "bounce_analysis": {
            "bounce_status": bounce_status,
            "confirmed_incident_count": len(incidents),
            "return_charge_count": len(charge_only_txs),
            "return_charges_total": _fmt(bounce_total),
            "distinct_return_references": distinct_ret_refs,
            "distinct_return_reference_count": len(distinct_ret_refs),
            "last_observed_bounce_date": last_bounce_date,
            "month_wise_bounce_history": dict(sorted(events_by_month.items())),
            "lender_wise_return_history": dict(sorted(lender_return_hist.items())),
            "unclear_count": len(unclear_events),
        },
        "balance_analysis": abb_info,
        "processing_metrics": {
            "schema_version": SCHEMA_VERSION,
            "rules_version": RULES_VERSION,
            "extraction_mode": ocr_result.get("extraction_mode", "fast_digital_table"),
            "api_calls_made": ocr_result.get("api_calls_made", 0),
            "cache_hit": ocr_result.get("cache_hit", False),
            "budget_exhausted": ocr_result.get("budget_exhausted", False),
            "token_usage": ocr_result.get("token_usage", {}),
            "categorized_pct": cat_coverage_pct,
        },
        "review_queue": needs_review_items[:100],
        "transactions": transactions,
    }

    if general_docs:
        report["general_document"] = general_docs

    return report
