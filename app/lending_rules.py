"""
Lending Underwriting Rules Engine:
- Structured Bank Narration Parser (UPI, IMPS, NEFT, RTGS, ACHInwDr, MClick, Gateways)
- Dedicated Bounce / Return-Event Detection (CHGS-ACHRet, ACH RETURN, NACH RET, ECS RETURN, CHQ RET, MANDATE FAIL, INSUFFICIENT FUNDS, UPIOR/)
- Recurring EMI & Obligation Clustering
- Salary & Average Bank Balance (ABB) Intelligence
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple


ZERO = Decimal("0.00")
TOL = Decimal("0.05")
HUNDRED = Decimal("100")


def _d_ex(val: Any, default: Optional[Decimal] = ZERO) -> Optional[Decimal]:
    if val is None or val == "":
        return default
    if isinstance(val, Decimal):
        return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    s = re.sub(r"[₹$€£,\s]", "", str(val).strip())
    try:
        return Decimal(s).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError):
        return default


def _d_sum(vals: List[Decimal]) -> Decimal:
    return sum(vals, ZERO)


def _d_mean(vals: List[Decimal]) -> Optional[Decimal]:
    if not vals:
        return None
    return (_d_sum(vals) / Decimal(len(vals))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _d_median(vals: List[Decimal]) -> Optional[Decimal]:
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return ((s[mid - 1] + s[mid]) / Decimal("2")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _d_cv_pct(vals: List[Decimal]) -> Decimal:
    if len(vals) < 2:
        return ZERO
    m = _d_mean(vals)
    if m is None or m == ZERO:
        return ZERO
    var = sum(((v - m) * (v - m) for v in vals), Decimal("0")) / Decimal(len(vals))
    stdev = var.sqrt()
    return (stdev / abs(m) * HUNDRED).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?(?:\s+[A-Z]{1,2})?$", re.IGNORECASE)
NON_PERSONAL_SALARY_KEYWORDS = (
    "IIFL", "FINCAP", "FINLEASE", "FINCORP", "FINSERV", "LOAN", "CREDITS",
    "LENDING", "AMPIRE", "MONEYVIEW", "MUTHOOT", "BAJAJ", "FIBE", "CASHE", "KREDIT",
    "NAVI", "KISSHT", "ZYPE", "RESPO", "NBFC", "CAPITAL",
)

MONTH_NAME_MAP = {
    "JAN": 1, "JANUARY": 1, "FEB": 2, "FEBRUARY": 2, "MAR": 3, "MARCH": 3,
    "APR": 4, "APRIL": 4, "MAY": 5, "JUN": 6, "JUNE": 6,
    "JUL": 7, "JULY": 7, "AUG": 8, "AUGUST": 8, "SEP": 9, "SEPT": 9, "SEPTEMBER": 9,
    "OCT": 10, "OCTOBER": 10, "NOV": 11, "NOVEMBER": 11, "DEC": 12, "DECEMBER": 12,
}

GATEWAY_PATTERNS = {
    "MCLICK": ("MCLICK", "MClick"),
    "PAYNETZ": ("PAYNETZ", "Paynetz"),
    "EASEBUZZ": ("EASEBUZZ", "Easebuzz"),
    "IBB:": ("IBB", "IbB"),
    "RAZORPAY": ("RAZORPAY", "Razorpay"),
    "CASHFREE": ("CASHFREE", "Cashfree"),
    "BILLDESK": ("BILLDESK", "BillDesk"),
    "ATOM": ("ATOM", "Atom Technologies"),
    "PAYU": ("PAYU", "PayU"),
    "TECHPROCESS": ("TECHPROCESS", "TechProcess"),
    "IBIBO": ("IBIBO", "Ibibo/PayU"),
}

IFSC_BANK_REGISTRY: Dict[str, str] = {
    "IBKL": "IDBI Bank",
    "KARB": "Karnataka Bank",
    "SBIN": "State Bank of India",
    "HDFC": "HDFC Bank",
    "ICIC": "ICICI Bank",
    "UBIN": "Union Bank of India",
    "BARB": "Bank of Baroda",
    "SCBL": "Standard Chartered Bank",
    "BDBL": "Bandhan Bank",
    "UTIB": "Axis Bank",
    "KKBK": "Kotak Mahindra Bank",
    "PUNB": "Punjab National Bank",
    "CNRB": "Canara Bank",
    "IDFB": "IDFC FIRST Bank",
    "YESB": "Yes Bank",
    "INDB": "IndusInd Bank",
    "FDRL": "Federal Bank",
    "IOBA": "Indian Overseas Bank",
    "IDIB": "Indian Bank",
    "BKID": "Bank of India",
    "CBIN": "Central Bank of India",
    "MAHB": "Bank of Maharashtra",
    "PSIB": "Punjab & Sind Bank",
    "UCBA": "UCO Bank",
    "KVBL": "Karur Vysya Bank",
    "TMBL": "Tamilnad Mercantile Bank",
    "CSBK": "CSB Bank",
    "DLXB": "Dhanlaxmi Bank",
    "DCBL": "DCB Bank",
    "CIUB": "City Union Bank",
    "SIBL": "South Indian Bank",
    "RATN": "RBL Bank",
    "AUBL": "AU Small Finance Bank",
    "ESFB": "Equitas Small Finance Bank",
    "UJVN": "Ujjivan Small Finance Bank",
    "JAKA": "Jammu & Kashmir Bank",
    "SRCB": "Saraswat Bank",
    "AIRP": "Airtel Payments Bank",
    "PYTM": "Paytm Payments Bank",
    "FINO": "Fino Payments Bank",
    "JIOP": "Jio Payments Bank",
    "CITI": "Citibank",
    "HSBC": "HSBC Bank",
    "DEUT": "Deutsche Bank",
    "DBSS": "DBS Bank India",
}

# Ordered longest/most-specific first so "Union Bank of India" / "State Bank of India"
# always match before shorter substrings like "Bank of India" or "Indian Bank".
BANK_HEADER_ALIASES: List[Tuple[str, str, str]] = [
    (r"\bKOTAK\s+MAHINDRA\s+BANK\b|\bKOTAK\s+BANK\b", "KKBK", "Kotak Mahindra Bank"),
    (r"\bSTATE\s+BANK\s+OF\s+INDIA\b|\bONLINESBI\b|\bSBI\s+(?:BANK|SAVINGS|CURRENT|ACCOUNT|STATEMENT)\b", "SBIN", "State Bank of India"),
    (r"\bUNION\s+BANK\s+OF\s+INDIA\b|\bUNION\s+BANK\b", "UBIN", "Union Bank of India"),
    (r"\bCENTRAL\s+BANK\s+OF\s+INDIA\b", "CBIN", "Central Bank of India"),
    (r"\bSOUTH\s+INDIAN\s+BANK\b", "SIBL", "South Indian Bank"),
    (r"\bINDIAN\s+OVERSEAS\s+BANK\b", "IOBA", "Indian Overseas Bank"),
    (r"\bPUNJAB\s+NATIONAL\s+BANK\b", "PUNB", "Punjab National Bank"),
    (r"\bPUNJAB\s*(?:&|AND)\s*SIND\s+BANK\b", "PSIB", "Punjab & Sind Bank"),
    (r"\bBANK\s+OF\s+BARODA\b", "BARB", "Bank of Baroda"),
    (r"\bBANK\s+OF\s+MAHARASHTRA\b", "MAHB", "Bank of Maharashtra"),
    (r"\bBANK\s+OF\s+INDIA\b", "BKID", "Bank of India"),
    (r"\bHDFC\s+BANK\b", "HDFC", "HDFC Bank"),
    (r"\bICICI\s+BANK\b", "ICIC", "ICICI Bank"),
    (r"\bAXIS\s+BANK\b", "UTIB", "Axis Bank"),
    (r"\bCANARA\s+BANK\b", "CNRB", "Canara Bank"),
    (r"\bIDBI\s+BANK\b", "IBKL", "IDBI Bank"),
    (r"\bKARNATAKA\s+BANK\b", "KARB", "Karnataka Bank"),
    (r"\bIDFC\s+FIRST\s+BANK\b|\bIDFC\s+BANK\b", "IDFB", "IDFC FIRST Bank"),
    (r"\bINDUSIND\s+BANK\b", "INDB", "IndusInd Bank"),
    (r"\bFEDERAL\s+BANK\b", "FDRL", "Federal Bank"),
    (r"\bBANDHAN\s+BANK\b", "BDBL", "Bandhan Bank"),
    (r"\bINDIAN\s+BANK\b", "IDIB", "Indian Bank"),
    (r"\bYES\s+BANK\b", "YESB", "Yes Bank"),
    (r"\bUCO\s+BANK\b", "UCBA", "UCO Bank"),
    (r"\bRBL\s+BANK\b", "RATN", "RBL Bank"),
    (r"\bKARUR\s+VYSYA\s+BANK\b", "KVBL", "Karur Vysya Bank"),
    (r"\bTAMILNAD\s+MERCANTILE\s+BANK\b", "TMBL", "Tamilnad Mercantile Bank"),
    (r"\bCITY\s+UNION\s+BANK\b", "CIUB", "City Union Bank"),
    (r"\bCSB\s+BANK\b", "CSBK", "CSB Bank"),
    (r"\bDHANLAXMI\s+BANK\b", "DLXB", "Dhanlaxmi Bank"),
    (r"\bDCB\s+BANK\b", "DCBL", "DCB Bank"),
    (r"\bAU\s+SMALL\s+FINANCE\s+BANK\b", "AUBL", "AU Small Finance Bank"),
    (r"\bEQUITAS\s+SMALL\s+FINANCE\s+BANK\b", "ESFB", "Equitas Small Finance Bank"),
    (r"\bUJJIVAN\s+SMALL\s+FINANCE\s+BANK\b", "UJVN", "Ujjivan Small Finance Bank"),
    (r"\bJAMMU\s*(?:&|AND)\s*KASHMIR\s+BANK\b|\bJ\s*&\s*K\s+BANK\b", "JAKA", "Jammu & Kashmir Bank"),
    (r"\bSARASWAT\s+BANK\b", "SRCB", "Saraswat Bank"),
    (r"\bSTANDARD\s+CHARTERED(?:\s+BANK)?\b", "SCBL", "Standard Chartered Bank"),
    (r"\bCITIBANK\b|\bCITI\s+BANK\b", "CITI", "Citibank"),
    (r"\bHSBC(?:\s+BANK)?\b", "HSBC", "HSBC Bank"),
    (r"\bDEUTSCHE\s+BANK\b", "DEUT", "Deutsche Bank"),
    (r"\bDBS\s+BANK\b", "DBSS", "DBS Bank India"),
    (r"\bAIRTEL\s+PAYMENTS\s+BANK\b", "AIRP", "Airtel Payments Bank"),
    (r"\bPAYTM\s+PAYMENTS\s+BANK\b", "PYTM", "Paytm Payments Bank"),
    (r"\bFINO\s+PAYMENTS\s+BANK\b", "FINO", "Fino Payments Bank"),
    (r"\bJIO\s+PAYMENTS\s+BANK\b", "JIOP", "Jio Payments Bank"),
]

_IFSC_CODE_RE = re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b")
_LABELED_IFSC_RE = re.compile(
    r"(?:IFS\s*Code|IFSC\s*(?:Code|No\.?)?|RTGS\s*/?\s*NEFT\s*IFSC(?:\s*Code)?)\s*[:\-=]?\s*([A-Z]{4}0[A-Z0-9]{6})\b",
    re.IGNORECASE,
)
_TX_ROW_HINT_RE = re.compile(
    r"(?:^\s*(?:\d+\s+)?(?:\d{1,2}[-/\s](?:\d{1,2}|[A-Za-z]{3,9})[-/\s]\d{2,4}|\d{4}[-/]\d{2}[-/]\d{2})\b)"
    r"|(?:\b(?:UPI|NEFT|IMPS|RTGS|ACH|NACH|ECS|BY\s+TRANSFER|TO\s+TRANSFER|MB:|IB:|PCD/)\b.*[\d,]+\.\d{2})",
    re.IGNORECASE,
)
_TABLE_HDR_RE = re.compile(
    r"(?:\b(?:txn|tran|trans|transaction|post|posting)?\s*date\b.*\b(?:description|narration|particulars|remarks|details|debit|withdrawal|credit|deposit|balance)\b)"
    r"|(?:\b(?:withdrawal|debit)\b.*\b(?:deposit|credit)\b.*\bbalance\b)",
    re.IGNORECASE,
)

CANONICAL_LENDER_REGISTRY: List[Tuple[Tuple[str, ...], str]] = [
    (("BAJAJ FINANCE", "BAJAJ FIN", "BFL"), "Bajaj Finance Ltd"),
    (("AKARA CAPITAL", "AKARACAPITAL"), "Akara Capital Advisors (Stashfin)"),
    (("NAVI FINSERV", "NAVIFINSERV", "NAVI"), "Navi Finserv Ltd"),
    (("MPOKKET", "M POKKET", "CF.MPOKKET"), "mPokket Financial Services"),
    (("KISSHT", "ONEMI"), "Kissht (OnEMI Technology)"),
    (("RESPO FINANCIAL", "RESPOFIN"), "Respo Financial Capital (Zype)"),
    (("NAMAN FINLEASE", "NAMANFINLEASE"), "Naman Finlease Pvt Ltd"),
    (("ZAYLO",), "Zaylo Loan"),
    (("MUTHOOT",), "Muthoot Finance"),
    (("HERO FIN",), "Hero FinCorp"),
    (("KREDITBEE", "KREDIT"), "KreditBee"),
    (("CREDITSEA",), "CreditSea Finance"),
    (("CASHE",), "CASHe"),
    (("FIBE", "EARLYSALARY"), "Fibe (EarlySalary)"),
    (("RUPEEK",), "Rupeek Fintech"),
    (("MONEYVIEW", "WHIZDM"), "Moneyview Loans"),
    (("AMPIRE FINANCE", "AMPIRE"), "Ampire Finance Pvt Ltd"),
    (("AMAN FINCAP",), "Aman Fincap Ltd"),
    (("FOCUS INDUSTRIAL",), "Focus Industrial Resources"),
    (("IIFL",), "IIFL Finance"),
    (("CHOLAMANDALAM", "CHOLA"), "Cholamandalam Investment & Finance"),
    (("ADITYA BIRLA",), "Aditya Birla Finance"),
    (("SMFG", "FULLERTON"), "SMFG India Credit"),
    (("TATA CAPITAL",), "Tata Capital"),
    (("L&T FINANCE", "LNTFIN"), "L&T Finance"),
    (("HDB FINANCIAL",), "HDB Financial Services"),
    (("PIRAMAL",), "Piramal Capital & Housing Finance"),
    (("POONAWALLA",), "Poonawalla Fincorp"),
    (("PAYU FIN", "LAZYPAY"), "PayU Finance / LazyPay"),
]

PROCESSOR_MANDATE_KEYS: Dict[str, str] = {
    "CTRAZORPAY": "Razorpay",
    "RAZORPAYSOFTWARE": "Razorpay",
    "RAZORPAY": "Razorpay",
    "CASHFREE PAYMENTS": "Cashfree",
    "CASHFREE": "Cashfree",
    "EASEBUZZ": "Easebuzz",
    "PAYNETZ": "Paynetz",
    "BILLDESK": "BillDesk",
    "PAYU": "PayU",
}

CANONICAL_MERCHANT_REGISTRY: List[Tuple[Tuple[str, ...], str]] = [
    (("SWIGGY",), "Swiggy"),
    (("ZOMATO",), "Zomato"),
    (("BLINKIT",), "Blinkit"),
    (("ZEPTO",), "Zepto"),
    (("BIGBASKET",), "BigBasket"),
    (("DMART",), "DMart"),
    (("AMAZONPAY", "AMAZON"), "Amazon"),
    (("FLIPKART", "EKART"), "Flipkart"),
    (("MYNTRA",), "Myntra"),
    (("AJIO",), "AJIO"),
    (("NYKAA",), "Nykaa"),
    (("MEESHO",), "Meesho"),
    (("CARATLANE", "CARAT LANE"), "CaratLane"),
    (("APPLE",), "Apple"),
    (("PLAYSTORE", "GOOGLEPLAY", "GOOGLE/UTIB"), "Google Play"),
    (("UBER",), "Uber"),
    (("OLA ", "OLACABS"), "Ola"),
    (("RAPIDO",), "Rapido"),
    (("IRCTC",), "IRCTC"),
    (("MAKEMYTRIP",), "MakeMyTrip"),
    (("INDIGO",), "IndiGo"),
    (("AIRTEL",), "Airtel"),
    (("JIOFIBER", "JIO "), "Jio"),
    (("VODAFONE",), "Vodafone Idea"),
    (("BESCOM",), "BESCOM"),
    (("ZERODHA",), "Zerodha"),
    (("GROWW",), "Groww"),
    (("UPSTOX",), "Upstox"),
    (("APOLLO",), "Apollo Pharmacy"),
    (("MEDPLUS",), "MedPlus"),
    (("1MG",), "Tata 1mg"),
    (("PHARMEASY",), "PharmEasy"),
    (("CRED CLUB", "CRED."), "CRED"),
    (("WOW TV",), "Wow TV"),
    (("KUKU TV", "KUKUTV"), "Kuku TV"),
]


def classify_lender_or_processor(raw_payee: str, narration: str = "") -> Dict[str, Any]:
    """Resolve canonical lender name and distinguish payment aggregators/processors from direct lenders."""
    combined = f"{raw_payee or ''} {narration or ''}".upper()
    cleaned = re.sub(r"^\s*(?:ACHINWDR|ACH INW|MAND DR|NACH)-?\s*", "", raw_payee or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"/\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?.*$", "", cleaned).strip(" /:-")

    matched_processor: Optional[str] = None
    for pk, pname in PROCESSOR_MANDATE_KEYS.items():
        if pk in combined:
            matched_processor = pname
            break
    if not matched_processor and (".RZP" in combined or "CF." in combined):
        matched_processor = "Razorpay" if ".RZP" in combined else "Cashfree"

    for keys, cname in CANONICAL_LENDER_REGISTRY:
        if any(k in combined for k in keys):
            return {
                "canonical_name": cname if not matched_processor else f"{cname} (via {matched_processor})",
                "base_lender": cname,
                "lender_verified": True,
                "is_payment_processor_only": False,
                "processor_name": matched_processor,
            }

    if matched_processor:
        return {
            "canonical_name": f"{matched_processor} Mandate (Processor-Collected)",
            "base_lender": cleaned or matched_processor,
            "lender_verified": False,
            "is_payment_processor_only": True,
            "processor_name": matched_processor,
        }

    return {
        "canonical_name": cleaned or "UNKNOWN",
        "base_lender": cleaned or "UNKNOWN",
        "lender_verified": True,
        "is_payment_processor_only": False,
        "processor_name": None,
    }


def normalize_merchant_name(narration: str, counterparty: Optional[str]) -> Optional[str]:
    """Resolve raw merchant descriptor to a canonical merchant alias if known."""
    hay = f"{narration or ''} {counterparty or ''}".upper()
    for keys, label in CANONICAL_MERCHANT_REGISTRY:
        if any(k in hay for k in keys):
            return label
    return None


def _is_tx_narration_line(line: str) -> bool:
    """Return True when a text line looks like a transaction row or payment narration."""
    s = (line or "").strip()
    if not s:
        return False
    if _TX_ROW_HINT_RE.search(s):
        return True
    u = s.upper()
    if any(tok in u for tok in ("UPI/", "UPI:", "IMPS/", "IMPS-", "NEFT-", "NEFT/", "NEFT CR-", "NEFT DR-", "RTGS-", "RTGS/", "ACHINW", "NACH/", "BENEFICIARY", "REMITTER")):
        if not re.search(r"(?:RTGS\s*/?\s*NEFT\s*IFSC|BRANCH\s*IFSC|IFSC\s*CODE)", u):
            return True
    return False


def extract_header_and_branch_text(raw_text: str) -> Dict[str, str]:
    """
    Separate statement text into:
      - header_text: Account/bank header lines before the transaction table
      - branch_text: Non-transaction branch/summary/footer lines (e.g. after End of Statement)
      - transaction_text: Lines inside the transaction table / transaction rows
    Works cleanly on both multi-line digital text and single-line OCR text.
    """
    text = (raw_text or "").strip()
    if not text:
        return {"header_text": "", "branch_text": "", "transaction_text": ""}

    if "\n" not in text:
        # Single-line OCR text: split before table header or first transaction-row date+amount
        cut_pos = len(text)
        m_tbl = _TABLE_HDR_RE.search(text)
        if m_tbl:
            cut_pos = min(cut_pos, m_tbl.start())
        m_tx = re.search(
            r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})\b[^.\n]{0,120}\b[\d,]+\.\d{2}\b",
            text,
        )
        if m_tx:
            # Make sure we don't cut inside "Statement Period: 01 Oct 2026 - 31 Oct 2026"
            prefix_snip = text[max(0, m_tx.start() - 35) : m_tx.start()].lower()
            if not any(k in prefix_snip for k in ("period", "statement", "from", "date:")):
                cut_pos = min(cut_pos, m_tx.start())
        hdr_part = text[:cut_pos].strip()
        tx_part = text[cut_pos:].strip()
        branch_part = ""
        m_end = re.search(r"\b(?:End\s+of\s+Statement|Account\s+Summary|Statement\s+Summary|Branch\s+Address)\b", tx_part, re.IGNORECASE)
        if m_end:
            branch_part = tx_part[m_end.start() :].strip()
            tx_part = tx_part[: m_end.start()].strip()
        return {"header_text": hdr_part, "branch_text": branch_part, "transaction_text": tx_part}

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    header_lines: List[str] = []
    branch_lines: List[str] = []
    tx_lines: List[str] = []

    in_tx_table = False
    in_post_footer = False
    for ln in lines:
        low = ln.lower()
        if not in_tx_table:
            if _TABLE_HDR_RE.search(ln) or _is_tx_narration_line(ln):
                in_tx_table = True
                tx_lines.append(ln)
            else:
                header_lines.append(ln)
            continue

        if any(mk in low for mk in ("end of statement", "account summary", "statement summary", "branch address", "branch details", "home branch")):
            in_post_footer = True

        if in_post_footer and not _is_tx_narration_line(ln):
            branch_lines.append(ln)
        else:
            tx_lines.append(ln)

    return {
        "header_text": "\n".join(header_lines),
        "branch_text": "\n".join(branch_lines),
        "transaction_text": "\n".join(tx_lines),
    }


def _match_bank_from_header_text(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Identify canonical (bank_code, bank_name) from statement header/branch text only."""
    if not text:
        return None, None
    norm = re.sub(r"\s+", " ", text).strip()
    # Check both normal spacing and CamelCase/glued OCR spacing (e.g. KotakMahindraBank)
    spaced_camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", norm)
    for hay in (norm.upper(), spaced_camel.upper()):
        for pat, bcode, bname in BANK_HEADER_ALIASES:
            if re.search(pat, hay, re.IGNORECASE):
                return bcode, bname
    # Also match glued uppercase OCR strings (e.g. "STATEBANKOFINDIA") longest-first
    compact = re.sub(r"[^A-Z0-9]", "", norm.upper())
    if compact:
        for _, bcode, bname in BANK_HEADER_ALIASES:
            compact_name = re.sub(r"[^A-Z0-9]", "", bname.upper())
            if len(compact_name) >= 7 and compact_name in compact:
                return bcode, bname
    return None, None


def _extract_header_ifscs(header_text: str, branch_text: str) -> List[Tuple[str, str]]:
    """Extract (ifsc, source_label) strictly from header and branch sections, never transactions."""
    found: List[Tuple[str, str]] = []
    seen: set = set()
    for block_txt, lbl_src, raw_src in (
        (header_text, "header_ifsc", "header_ifsc"),
        (branch_text, "branch_details_ifsc", "branch_details_ifsc"),
    ):
        if not block_txt:
            continue
        for ln in block_txt.splitlines():
            if _is_tx_narration_line(ln):
                continue
            for m in _LABELED_IFSC_RE.finditer(ln.upper()):
                code = m.group(1).upper()
                if code not in seen:
                    seen.add(code)
                    found.append((code, lbl_src))
        for ln in block_txt.splitlines():
            if _is_tx_narration_line(ln):
                continue
            for m in _IFSC_CODE_RE.finditer(ln.upper()):
                code = m.group(1).upper()
                if code not in seen:
                    seen.add(code)
                    found.append((code, raw_src))
    return found


def normalize_bank_metadata(
    merged_header: Dict[str, Any],
    pages: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Canonicalize bank_name, bank_code, and ifsc using verified statement header /
    account-info / branch-details evidence ONLY. Never promotes IFSC codes from
    transaction narrations, beneficiary/remitter remarks, or UPI/NEFT/IMPS strings.
    Flags conflicting bank vs IFSC evidence for review instead of silently misattributing.
    """
    raw_ifsc = (merged_header.get("ifsc") or "").strip().upper()
    raw_code = (merged_header.get("bank_code") or "").strip().upper()
    raw_name = (merged_header.get("bank_name") or "").strip()

    # 1. Partition page texts into header/branch sections vs transaction narrations
    header_chunks: List[str] = []
    branch_chunks: List[str] = []
    tx_ifscs: set = set()

    for idx, p in enumerate(pages or []):
        txt = (p.get("raw_text") or p.get("ocr_text") or "").strip()
        if txt:
            parts = extract_header_and_branch_text(txt)
            if idx == 0 and parts["header_text"]:
                header_chunks.append(parts["header_text"])
            elif idx == len(pages) - 1 and parts["header_text"]:
                # Include top/summary block of last page only if non-transactional
                non_tx_hdr = "\n".join(
                    ln for ln in parts["header_text"].splitlines() if not _is_tx_narration_line(ln)
                )
                if non_tx_hdr:
                    branch_chunks.append(non_tx_hdr)
            if parts["branch_text"]:
                branch_chunks.append(parts["branch_text"])
            if parts["transaction_text"]:
                for m in _IFSC_CODE_RE.finditer(parts["transaction_text"].upper()):
                    tx_ifscs.add(m.group(1).upper())

        for tx in p.get("transactions") or []:
            nar = str(tx.get("narration") or tx.get("original_narration") or "").upper()
            for m in _IFSC_CODE_RE.finditer(nar):
                tx_ifscs.add(m.group(1).upper())

    header_text_all = "\n".join(header_chunks).strip()
    branch_text_all = "\n".join(branch_chunks).strip()
    header_scope_text = f"{header_text_all}\n{branch_text_all}".strip()
    has_page_text = bool(header_scope_text)

    header_ifscs = _extract_header_ifscs(header_text_all, branch_text_all)
    header_ifsc_map = {code: src for code, src in header_ifscs}

    # 2. Identify issuing bank name from header text & raw_name
    bad_name_markers = (
        "GROUP OF", "INST", "INSTITUTE", "UNIVERSITY", "COLLEGE", "EDUCATIONAL",
        "PRIVATE LIMITED", "PVT LTD", "LIMITED", "BRANCH", "ROAD", "CROSS",
        "NAGAR", "LAYOUT", "FLOOR", "STREET",
    )
    shorthand_alias_map = {
        "SBI": ("SBIN", "State Bank of India"),
        "HDFC": ("HDFC", "HDFC Bank"),
        "ICICI": ("ICIC", "ICICI Bank"),
        "BOB": ("BARB", "Bank of Baroda"),
        "PNB": ("PUNB", "Punjab National Bank"),
        "UNION": ("UBIN", "Union Bank of India"),
        "KARNATAKA": ("KARB", "Karnataka Bank"),
        "KOTAK": ("KKBK", "Kotak Mahindra Bank"),
        "AXIS": ("UTIB", "Axis Bank"),
        "YES": ("YESB", "Yes Bank"),
    }
    raw_name_u = raw_name.upper()
    is_raw_name_suspect = (
        not raw_name
        or len(raw_name) < 4
        or raw_name_u in ("UNKNOWN", "UNKNOWN BANK", "NULL", "NONE")
        or raw_name_u in shorthand_alias_map
        or any(mk in raw_name_u for mk in bad_name_markers)
    )

    hdr_txt_code, hdr_txt_bank = _match_bank_from_header_text(header_scope_text)
    raw_matched_code, raw_matched_bank = _match_bank_from_header_text(raw_name)
    if not raw_matched_code and raw_name_u in shorthand_alias_map and len(raw_name_u) <= 5:
        # Handle explicit shorthand like "SBI" when not polluted
        raw_matched_code, raw_matched_bank = shorthand_alias_map[raw_name_u]

    # 3. Inspect candidate IFSC from merged_header (never trusting transaction IFSCs)
    cand_ifsc: Optional[str] = None
    cand_ifsc_src = "header_ifsc"
    m_raw = _IFSC_CODE_RE.search(raw_ifsc)
    if m_raw:
        cand_ifsc = m_raw.group(1).upper()
        cand_ifsc_src = "header_ifsc"
    else:
        m_code = _IFSC_CODE_RE.search(raw_code)
        if m_code:
            cand_ifsc = m_code.group(1).upper()
            cand_ifsc_src = "header_bank_code_swapped"
        else:
            m_nm = _IFSC_CODE_RE.search(raw_name_u)
            if m_nm:
                cand_ifsc = m_nm.group(1).upper()
                cand_ifsc_src = "header_bank_name"

    ifsc_val: Optional[str] = None
    ifsc_source = "not_found"
    rejected_tx_ifsc: Optional[str] = None
    conflict_reasons: List[str] = []

    if has_page_text:
        if cand_ifsc and cand_ifsc in header_ifsc_map:
            ifsc_val = cand_ifsc
            ifsc_source = header_ifsc_map[cand_ifsc] if cand_ifsc_src == "header_ifsc" else cand_ifsc_src
        elif header_ifscs:
            # Prefer a header IFSC matching the header bank if multiple appear
            preferred = next(
                ((c, s) for c, s in header_ifscs if hdr_txt_code and c[:4] == hdr_txt_code),
                header_ifscs[0],
            )
            ifsc_val, ifsc_source = preferred
            if cand_ifsc and cand_ifsc != ifsc_val and cand_ifsc in tx_ifscs:
                rejected_tx_ifsc = cand_ifsc
        elif cand_ifsc:
            # Header text exists, but cand_ifsc is NOT in the header/branch section!
            # Reject transaction-level or hallucinated IFSCs completely.
            rejected_tx_ifsc = cand_ifsc
            ifsc_val = None
            ifsc_source = "not_found"
    else:
        # No raw page text available (e.g. structured/unit-test header dict):
        if cand_ifsc:
            if cand_ifsc in tx_ifscs and (
                (raw_matched_code and cand_ifsc[:4] != raw_matched_code) or not raw_matched_code
            ):
                rejected_tx_ifsc = cand_ifsc
                ifsc_val = None
                ifsc_source = "not_found"
            else:
                ifsc_val = cand_ifsc
                ifsc_source = cand_ifsc_src

    # 4. Resolve final bank_name and bank_code with strict header precedence & conflict check
    ifsc_prefix = ifsc_val[:4] if ifsc_val else None
    ifsc_canonical_bank = IFSC_BANK_REGISTRY.get(ifsc_prefix or "")

    # Effective header bank identity: verified page header text beats LLM raw_name when raw_name was polluted
    eff_hdr_code = hdr_txt_code or (raw_matched_code if not is_raw_name_suspect else None)
    eff_hdr_bank = hdr_txt_bank or (raw_matched_bank if not is_raw_name_suspect else None)

    if hdr_txt_bank and raw_matched_bank and hdr_txt_code != raw_matched_code:
        # OpenAI / header dict bank_name contradicted the actual PDF header text (e.g., LLM hallucinated YES BANK on SBI statement)
        if not (rejected_tx_ifsc and raw_matched_code == rejected_tx_ifsc[:4]):
            conflict_reasons.append(
                f"Header text bank '{hdr_txt_bank}' differs from extracted bank_name '{raw_name}'."
            )

    bank_metadata_conflict = False
    if eff_hdr_code and ifsc_val and ifsc_prefix != eff_hdr_code:
        # Conflict between header bank name and IFSC prefix!
        # NEVER allow conflicting IFSC to override a valid header bank name.
        bank_metadata_conflict = True
        conflict_reasons.append(
            f"Issuing bank '{eff_hdr_bank}' ({eff_hdr_code}) conflicts with IFSC '{ifsc_val}' ({ifsc_canonical_bank or ifsc_prefix})."
        )
        if ifsc_val not in header_ifsc_map and has_page_text:
            ifsc_val = None
            ifsc_source = "not_found"
        elif not has_page_text and ifsc_val in tx_ifscs:
            ifsc_val = None
            ifsc_source = "not_found"

    # Choose bank_name, bank_code, source & confidence
    if hdr_txt_bank:
        bank_name = hdr_txt_bank if (is_raw_name_suspect or (raw_matched_code and raw_matched_code != hdr_txt_code) or hdr_txt_bank.upper() not in raw_name_u) else raw_name
        # Preserve original casing like "HDFC BANK" when raw_name already matches hdr_txt_bank
        if raw_name and not is_raw_name_suspect and raw_matched_code == hdr_txt_code and hdr_txt_bank.upper() in raw_name_u:
            bank_name = raw_name
        bank_code = hdr_txt_code
        bank_name_src = "statement_header"
        bank_name_conf = 0.55 if bank_metadata_conflict else 0.95
    elif raw_name and not is_raw_name_suspect:
        bank_name = raw_name
        bank_code = raw_matched_code or (ifsc_prefix if not bank_metadata_conflict else None) or (
            raw_code if len(raw_code) == 4 and raw_code.isalpha() and (not rejected_tx_ifsc or raw_code != rejected_tx_ifsc[:4]) else None
        )
        bank_name_src = "statement_header"
        bank_name_conf = 0.55 if bank_metadata_conflict else 0.9
    elif ifsc_canonical_bank and not bank_metadata_conflict:
        bank_name = ifsc_canonical_bank
        bank_code = ifsc_prefix
        bank_name_src = f"ifsc_registry:{bank_code}"
        bank_name_conf = 0.98
    else:
        # Generic header bank fallback when raw_name was missing/suspect and no IFSC existed
        generic_bank_m = re.search(
            r"\b([A-Z][A-Za-z&.\s]{2,35}\bBANK(?:\s+(?:LTD|LIMITED|OF\s+INDIA))?)\b",
            header_scope_text,
            re.IGNORECASE,
        ) if header_scope_text else None
        generic_cand = generic_bank_m.group(1).strip() if generic_bank_m else None
        if generic_cand and "STATEMENT" not in generic_cand.upper():
            bank_name = generic_cand
            bank_code = None
            bank_name_src = "statement_header"
            bank_name_conf = 0.82
        else:
            bank_name = raw_matched_bank or raw_name or "Unknown Bank"
            bank_code = raw_matched_code or (raw_code if len(raw_code) == 4 and raw_code.isalpha() and (not rejected_tx_ifsc or raw_code != rejected_tx_ifsc[:4]) else None)
            bank_name_src = "fallback" if bank_name == "Unknown Bank" else "statement_header"
            bank_name_conf = 0.4 if bank_name == "Unknown Bank" else 0.85

    if conflict_reasons and not bank_metadata_conflict:
        bank_metadata_conflict = True
        bank_name_conf = min(bank_name_conf, 0.55)

    ifsc_conf = 0.0
    if ifsc_val:
        if bank_metadata_conflict:
            ifsc_conf = 0.45
        elif ifsc_source in ("header_ifsc", "branch_details_ifsc", "header_bank_code_swapped"):
            ifsc_conf = 0.98
        else:
            ifsc_conf = 0.85

    detection_method = "header_conflict_flagged" if bank_metadata_conflict else (
        f"{bank_name_src}+ifsc_registry" if ifsc_val and IFSC_BANK_REGISTRY.get(ifsc_val[:4]) else bank_name_src
    )

    normalized = dict(merged_header)
    normalized["ifsc"] = ifsc_val
    normalized["bank_code"] = bank_code
    normalized["bank_name"] = bank_name
    normalized["_bank_metadata_conflict"] = bank_metadata_conflict
    normalized["_bank_metadata_conflict_reason"] = "; ".join(conflict_reasons) if conflict_reasons else None
    normalized["_rejected_tx_ifsc"] = rejected_tx_ifsc
    normalized["_bank_detection_method"] = detection_method

    evidence = {
        "bank_name": {"value": bank_name, "confidence": bank_name_conf, "source": bank_name_src},
        "ifsc": {"value": ifsc_val, "confidence": ifsc_conf, "source": ifsc_source if ifsc_val else "not_found"},
        "bank_code": {
            "value": bank_code,
            "confidence": (0.55 if bank_metadata_conflict else 0.98) if bank_code else 0.0,
            "source": "ifsc_prefix" if (ifsc_val and not bank_metadata_conflict) else ("header_bank_name" if bank_code else "not_found"),
        },
        "account_holder_name": {
            "value": merged_header.get("account_holder_name"),
            "confidence": 0.9 if merged_header.get("account_holder_name") else 0.0,
            "source": "statement_header" if merged_header.get("account_holder_name") else "not_found",
        },
        "account_number_masked": {
            "value": merged_header.get("account_number_masked"),
            "confidence": 0.9 if merged_header.get("account_number_masked") else 0.0,
            "source": "statement_header" if merged_header.get("account_number_masked") else "not_found",
        },
        "period_start": {
            "value": merged_header.get("period_start"),
            "confidence": 0.95 if merged_header.get("period_start") else 0.0,
            "source": "statement_header" if merged_header.get("period_start") else "derived_from_transactions",
        },
        "period_end": {
            "value": merged_header.get("period_end"),
            "confidence": 0.95 if merged_header.get("period_end") else 0.0,
            "source": "statement_header" if merged_header.get("period_end") else "derived_from_transactions",
        },
    }
    return normalized, evidence


def detect_payment_gateway(narration: str) -> Optional[str]:
    """Return settlement gateway identifier when narration is an MClick / aggregator settlement."""
    u = (narration or "").upper()
    if "MCLICK" in u:
        if "PAYNETZ" in u:
            return "PAYNETZ_MCLICK"
        if "EASEBUZZ" in u:
            return "EASEBUZZ_MCLICK"
        if "IBB:" in u:
            return "IBB_MCLICK"
        return "MCLICK"
    if any(k in u for k in ("PAYNETZ:", "EASEBUZZ:", "IBB:MCLICK", "BILLDESK/", "TECHPROCESS")):
        for kw, (code, _) in GATEWAY_PATTERNS.items():
            if kw in u:
                return code
    return None


def parse_narration_details(narration: str) -> Dict[str, Any]:
    """
    Parse internal structure of Indian/global bank transaction narrations:
    returns channel, counterparty, reference_number, payment_gateway, and special flags.
    """
    nar = (narration or "").strip()
    u = nar.upper()

    channel = "OTHER"
    counterparty: Optional[str] = None
    ref: Optional[str] = None
    gateway: Optional[str] = None
    is_mclick = False
    is_ach_mandate = False
    is_upi_reversal = False

    # 1. Detect MClick & Payment Gateways
    if "MCLICK" in u:
        is_mclick = True
        channel = "MCLICK"
        if u.startswith("PAYNETZ:MCLICK:"):
            gateway = "Paynetz (MClick)"
            parts = nar.split(":")
            if len(parts) >= 3:
                ref = parts[2].strip() or None
            counterparty = "PAYNETZ MCLICK"
        elif u.startswith("EASEBUZZ:MCLICK:"):
            gateway = "Easebuzz (MClick)"
            parts = nar.split(":")
            if len(parts) >= 3:
                ref = parts[2].strip() or None
            counterparty = "EASEBUZZ MCLICK"
        elif u.startswith("IBB:MCLICK:"):
            gateway = "IbB (MClick)"
            parts = nar.split(":")
            if len(parts) >= 3:
                ref = parts[2].strip() or None
            counterparty = "IBB MCLICK"
        else:
            gateway = "MClick"
            m_by = re.search(r"MCLICK/BY\s+([^/]+)", nar, re.IGNORECASE)
            if m_by:
                counterparty = m_by.group(1).strip()
            m_ref = re.search(r"//(\d+)/", nar)
            if m_ref:
                ref = m_ref.group(1)

    if not gateway:
        for kw, (gw_code, gw_label) in GATEWAY_PATTERNS.items():
            if kw in u:
                gateway = gw_label
                break

    # 2. Dedicated Return / Charge / Mandate formats
    umrn: Optional[str] = None
    m_umrn = re.search(r"\bUMRN[:\s\-]*([A-Z0-9]{12,24})\b", u)
    if m_umrn:
        umrn = m_umrn.group(1)

    if u.startswith("ACH-RTN-CHRG"):
        channel = "NACH"
        is_ach_mandate = True
        m_ch = re.match(r"ACH-RTN-CHRG-([A-Z0-9]+)", nar, re.IGNORECASE)
        if m_ch:
            ref = ref or m_ch.group(1).strip()
        counterparty = "ACH RETURN CHARGE"
    elif u.startswith("CHGS-ACHRET") or "ACHRET" in u.replace("-", "").replace(" ", ""):
        channel = "NACH"
        parts = nar.split("-")
        if len(parts) >= 6:
            counterparty = "-".join(parts[5:]).strip()
        m_rn = re.search(r"RN-(\d+)", nar, re.IGNORECASE)
        if m_rn:
            ref = m_rn.group(1)
    elif u.startswith("ACHINWDR-") or u.startswith("ACHINW-") or "ACHINWDR" in u:
        channel = "NACH"
        is_ach_mandate = True
        rest = re.split(r"ACHINWDR-|ACHINW-", nar, maxsplit=1, flags=re.IGNORECASE)[-1]
        counterparty = rest.split("/")[0].strip()
    elif u.startswith("RET-UPI/") or u.startswith("UPIOR/"):
        channel = "UPI"
        is_upi_reversal = True
        parts = nar.split("/")
        if len(parts) >= 2 and parts[1].strip():
            ref = ref or parts[1].strip()
        if len(parts) >= 3 and parts[2].strip():
            counterparty = parts[2].strip()
    elif u.startswith(("ACHGEN-", "ACH ", "ENACH", "NACH")):
        channel = "NACH"
        is_ach_mandate = True
    elif "UPI" in u and channel == "OTHER":
        channel = "UPI"
    elif "IMPS" in u and channel == "OTHER":
        channel = "IMPS"
    elif "NEFT" in u and channel == "OTHER":
        channel = "NEFT"
    elif "RTGS" in u and channel == "OTHER":
        channel = "RTGS"
    elif any(k in u for k in ("NACH", "EMANCH", "MAND ", "MANDATE", "ECS", "ACH ", "STANDING INSTRUCTION", "AUTO DEBIT")) and channel == "OTHER":
        channel = "NACH"
        is_ach_mandate = True
    elif ("POS:" in u or "POS " in u) and channel == "OTHER":
        channel = "POS"
    elif ("ATM" in u or "NFS/" in u) and channel == "OTHER":
        channel = "ATM"
    elif "EPAY/" in u and channel == "OTHER":
        channel = "ONLINE"
    elif any(k in u for k in ("RTNCHG", "CHGS-", "CHARGES", "SMS CHG")) and channel == "OTHER":
        channel = "BANK"

    # 3. Extract Counterparty & Reference Number (always preserving leading zeros!)
    if not counterparty and u.startswith("UPI/"):
        # Handle both UPI/<ref>/<name> (IDBI/NPCI) and UPI/DR/<ref>/<name> (SBI)
        m_dr_cr = re.search(r"^UPI/(?:DR|CR|REV)/([^/]+)(?:/([^/]+))?", nar, re.IGNORECASE)
        if m_dr_cr:
            first_seg = m_dr_cr.group(1).strip()
            second_seg = (m_dr_cr.group(2) or "").strip()
            if first_seg.isdigit() and len(first_seg) >= 8 and second_seg:
                ref = ref or first_seg
                counterparty = second_seg.strip(" -")
            else:
                counterparty = first_seg
        else:
            parts = nar.split("/")
            if len(parts) >= 2 and parts[1].strip():
                ref = ref or parts[1].strip()
            if len(parts) >= 3 and parts[2].strip():
                counterparty = parts[2].strip()

    if not counterparty:
        # UPI:110211971135:8217513678-2@ibl(B RAMACHANDRA):
        m_upi_paren = re.match(r"^UPI:(\d+):[^\(]*\(([^\)]+)\)", nar, re.IGNORECASE)
        if m_upi_paren:
            ref = ref or m_upi_paren.group(1)
            counterparty = m_upi_paren.group(2).strip()
        else:
            m_upi_vpa = re.match(r"^UPI:(\d+):([^:@\s]+)", nar, re.IGNORECASE)
            if m_upi_vpa:
                ref = ref or m_upi_vpa.group(1)
                counterparty = m_upi_vpa.group(2).strip()

    if not counterparty:
        # Handle SBI-style ".../DR/<ref>/<name>/..."
        m_dr_cr = re.search(r"/(?:DR|CR|REV)/([^/]+)(?:/([^/]+))?", nar, re.IGNORECASE)
        if m_dr_cr:
            first_seg = m_dr_cr.group(1).strip()
            second_seg = (m_dr_cr.group(2) or "").strip()
            if first_seg.isdigit() and len(first_seg) >= 8 and second_seg:
                ref = ref or first_seg
                counterparty = second_seg.strip(" -")
            else:
                counterparty = first_seg
                m_ref_u = re.search(r"/(?:DR|CR|REV)/", nar, re.IGNORECASE)
                prefix_parts = nar[: m_ref_u.start()].split("/")
                for pp in prefix_parts:
                    if pp.strip().isdigit() and len(pp.strip()) >= 8:
                        ref = ref or pp.strip()
                        break

    nar_clean_prefix = re.sub(r"^(?:RECD|SENT|PAID)\s*:\s*", "", nar, flags=re.IGNORECASE).strip()
    u_clean_prefix = nar_clean_prefix.upper()

    if not counterparty and u_clean_prefix.startswith(("IMPS/P2A-", "IMPS/P2P-", "IMPSAB/", "IMPSAR/", "IMPS/")):
        if "-" in nar_clean_prefix and u_clean_prefix.startswith("IMPS/P2"):
            parts = nar_clean_prefix.split("-")
            if len(parts) >= 3:
                ref = ref or parts[1].strip()
                counterparty = parts[2].strip()
        else:
            parts = re.split(r"[/\-]", nar_clean_prefix)
            if len(parts) >= 3:
                if parts[1].strip().isdigit():
                    ref = ref or parts[1].strip()
                counterparty = parts[2].strip()

    if not counterparty and channel == "IMPS":
        m_imps_glued = re.match(r"^(?:SENT\s*/?\s*)?IMPS[-:/\s]*(\d{8,16})[A-Za-z\s]*?([A-Za-z][A-Za-z0-9\s&.-]{2,35})", nar, re.IGNORECASE)
        if m_imps_glued:
            ref = ref or m_imps_glued.group(1).strip()
            cp_cand = m_imps_glued.group(2).split("/")[0].strip()
            if cp_cand and cp_cand.upper() not in ("IB", "IMPS", "IBIMPS"):
                counterparty = cp_cand

    if not counterparty and u.startswith(("RTGS-", "RTGS/", "NEFT-", "NEFT/", "NEFT:", "NEFT ", "RTGSO-", "NEFTO-")):
        if u.startswith("NEFT CR-"):
            parts = nar.split("-")
            if len(parts) >= 3:
                counterparty = parts[2].strip()
            if len(parts) >= 4:
                ref = ref or parts[3].strip().split()[0]
        elif re.match(r"^(?:NEFT|RTGS)/", u):
            parts = nar.split("/")
            if len(parts) >= 3 and parts[1].strip().isalnum() and any(ch.isdigit() for ch in parts[1]):
                ref = ref or parts[1].strip()
                counterparty = parts[2].strip()
            elif len(parts) >= 2:
                cp_raw = parts[1].strip()
                cp_clean = re.sub(r"^(?:SALARY|SAL)\s+", "", cp_raw, flags=re.IGNORECASE).strip()
                counterparty = cp_clean or cp_raw
        elif re.match(r"^NEFT-[A-Z0-9]{8,}-", u):
            # Format: NEFT-IDFB6304M3490005-IIFL
            parts = nar.split("-")
            ref = ref or parts[1].strip()
            counterparty = "-".join(parts[2:]).strip()
        else:
            parts = re.split(r"[:\-]", nar)
            for part in parts[1:]:
                p = part.strip()
                if p and not re.match(r"^[A-Z]{4}0\d{6}$", p) and len(p) >= 3:
                    counterparty = p[:40]
                    break

    if not counterparty and u.startswith("EPAY/TO:"):
        parts = nar.split("/")
        if len(parts) >= 2:
            counterparty = parts[1].replace("To:", "").strip()
        if len(parts) >= 3 and parts[2].strip().isdigit():
            ref = ref or parts[2].strip()

    if not counterparty and u.startswith("POS:"):
        counterparty = nar[4:].split("/")[0].strip()

    if not counterparty and u.startswith("NACH/"):
        parts = nar.split("/")
        if len(parts) >= 4:
            ref = ref or parts[2].strip()
            counterparty = parts[3].strip()

    if not counterparty and is_ach_mandate:
        clean_ach = re.sub(r"^(?:ACHGEN|ACH|ENACH|NACH)[\s\-:/]*", "", nar, flags=re.IGNORECASE).strip(" -:/")
        if clean_ach:
            counterparty = clean_ach

    if counterparty:
        counterparty = re.sub(r"\s+", " ", counterparty).strip(" /:-")[:45] or None

    return {
        "channel": channel,
        "counterparty": counterparty,
        "reference_number": ref,
        "umrn": umrn,
        "payment_gateway": gateway,
        "is_mclick": is_mclick,
        "is_ach_mandate": is_ach_mandate,
        "is_upi_reversal": is_upi_reversal,
    }


def repair_structural_transaction_artifacts(
    rtx: Dict[str, Any],
    prev_balance: Optional[Decimal] = None,
) -> Dict[str, Any]:
    """
    Purely structural repair helper for legacy/cached row artifacts (never bank-hardcoded):
    1) Separates HH:MM:SS transaction_time from swapped description in reference_number.
    2) Removes trailing Statement Summary blocks accidentally absorbed into the last row,
       resolving exact debit/credit amount via running balance continuity when available.
    """
    out = dict(rtx)
    nar = (out.get("narration") or "").strip()
    ref_raw = (out.get("reference_number") or "").strip()
    src_txt = (out.get("source_text") or "").strip()

    # Repair A: Statement Summary spillover into narration + dual debit/credit amounts
    has_summary_spill = bool(re.search(r"statement\s+summary|dr\s*count\s+cr\s*count", nar, re.IGNORECASE))
    if has_summary_spill:
        # Strip summary text from narration
        clean_nar = re.split(r"statement\s+summary", nar, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        out["narration"] = clean_nar
        nar = clean_nar

        d_val = _d_ex(out.get("debit"), ZERO) or ZERO
        c_val = _d_ex(out.get("credit"), ZERO) or ZERO
        bal_val = _d_ex(out.get("balance"), None)
        if d_val > ZERO and c_val > ZERO:
            # Verify via source_text or running balance continuity (never guess!)
            if prev_balance is not None and bal_val is not None:
                if abs((prev_balance - d_val) - bal_val) <= TOL:
                    out["credit"] = "0.00"
                    out["transaction_type"] = "DEBIT"
                elif abs((prev_balance + c_val) - bal_val) <= TOL:
                    out["debit"] = "0.00"
                    out["transaction_type"] = "CREDIT"
            elif src_txt:
                before_sum = re.split(r"statement\s+summary", src_txt, maxsplit=1, flags=re.IGNORECASE)[0]
                if f"{d_val:.2f}" in before_sum and f"{c_val:.2f}" not in before_sum:
                    out["credit"] = "0.00"
                    out["transaction_type"] = "DEBIT"
                elif f"{c_val:.2f}" in before_sum and f"{d_val:.2f}" not in before_sum:
                    out["debit"] = "0.00"
                    out["transaction_type"] = "CREDIT"

    # Repair B: Transaction time in narration while real narration sits in reference_number
    if TIME_ONLY_RE.match(nar) and ref_raw and (
        "/" in ref_raw or "-" in ref_raw or len(ref_raw) >= 10
    ):
        time_part = re.match(r"^(\d{1,2}:\d{2}(?::\d{2})?)", nar)
        if time_part and not out.get("transaction_time"):
            out["transaction_time"] = time_part.group(1)
        trailing_tok = ""
        m_trail = re.match(r"^\d{1,2}:\d{2}(?::\d{2})?\s+([A-Za-z0-9]{1,4})$", nar)
        if m_trail:
            trailing_tok = " " + m_trail.group(1)
        repaired_nar = (ref_raw + trailing_tok).strip()
        # Append continuation narration fragment before '|' if present in source_text
        if src_txt and "|" in src_txt and ref_raw in src_txt:
            after_pipe = re.split(r"statement\s+summary", src_txt.split("|", 1)[1], maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if after_pipe and len(after_pipe) <= 45 and after_pipe not in repaired_nar:
                repaired_nar = f"{repaired_nar} {after_pipe}".strip()
        out["narration"] = repaired_nar
        out["reference_number"] = None
        nd = parse_narration_details(repaired_nar)
        if nd["reference_number"]:
            out["reference_number"] = nd["reference_number"]
        if nd["channel"] != "OTHER":
            out["channel"] = nd["channel"]
        if nd["counterparty"]:
            out["counterparty"] = nd["counterparty"]

    return out


def classify_return_event(tx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Dedicated return-event detection engine supporting bank-specific narration formats:
    - CHGS-ACHRet -> ACH return charge
    - ACH RETURN / ECS/ACH RET / ACH CHARGES -> ACH return indicator
    - NACH RET / NACH FAIL / EMANCH -> NACH return indicator
    - ECS RETURN / ECS RET -> ECS return indicator
    - CHQ RET / CHEQUE RET / CLG RET -> Cheque return indicator
    - MANDATE FAIL -> Mandate failure
    - INSUFFICIENT FUNDS / INSUF BAL -> Possible payment failure
    - UPIOR/ -> UPI reversal (UNCLEAR, not a loan bounce)
    """
    u = (tx.get("narration_normalized") or tx.get("narration") or "").upper()
    u_compact = u.replace("-", "").replace("_", "")
    tx_type = tx.get("transaction_type", "DEBIT")

    # 1. Explicit UPI Reversals & Refunds (NOT a confirmed loan bounce)
    if u.startswith(("UPIOR/", "RET-UPI/")) or "UPI REVERSAL" in u or ("RET" in u and "UPI/" in u and tx_type == "CREDIT"):
        return {
            "classification": "UPI_REVERSAL",
            "status": "UNCLEAR",
            "instrument": "UPI",
            "kind": "UPI_REVERSAL",
            "is_confirmed_bounce": False,
            "returned_amount": None,
            "reason": "UPI reversal / refund entry (not a loan bounce)",
            "confidence": 0.75,
        }

    # 1b. GST on return charges & Mandate Registration (distinct from failed mandate event)
    if "GST" in u and any(k in u for k in ("ACH", "NACH", "ECS", "RET", "RETURN", "CHRG", "CHG", "BOUNCE")):
        return {
            "classification": "GST_ON_RETURN_CHARGE",
            "status": "CONFIRMED",
            "instrument": "NACH_ECS",
            "kind": "GST_ON_RETURN_CHARGE",
            "is_confirmed_bounce": False,
            "returned_amount": None,
            "reason": "GST component on return/bounce charge",
            "confidence": 0.9,
        }

    amt_val = float(tx.get("debit") or tx.get("credit") or 0.0)
    is_upi_autopay_setup = (
        ("UPI-AUTOPAY" in u or "UPI AUTOPAY" in u or "I MANDATE" in u)
        and amt_val <= 5.0
        and not any(k in u for k in ("RET", "RETURN", "FAIL", "BOUNCE", "CHRG", "CHG", "PENALTY"))
    )
    if is_upi_autopay_setup or any(k in u for k in ("MANDATE REG", "ENACH REG", "NACH REG", "ECS REG", "MANDATE VERIF")):
        return {
            "classification": "MANDATE_REGISTRATION_CHARGE",
            "status": "CONFIRMED",
            "instrument": "UPI_AUTOPAY" if "UPI" in u else "NACH_ECS",
            "kind": "MANDATE_REGISTRATION",
            "is_confirmed_bounce": False,
            "returned_amount": None,
            "reason": "Mandate registration / UPI AutoPay verification hit",
            "confidence": 0.92,
        }

    # 2. ACH-RTN-CHRG & CHGS-ACHRet (e.g. CHGS-ACHRet-030626-Amt7100-RN-11160-RAZORPAY or ACH-RTN-CHRG-3251224747)
    if (
        u.startswith("ACH-RTN-CHRG")
        or "ACH-RTN-CHRG" in u
        or "ACH-RTN" in u
        or "CHGS-ACHRET" in u
        or "ACHRET" in u_compact
        or "RTNCHG" in u
    ):
        m_amt = re.search(r"AMT\s*[:\-]?\s*([\d,]+(?:\.\d{1,2})?)", u)
        ret_amt_dec = _d_ex(m_amt.group(1), None) if m_amt else None
        ret_amt = f"{ret_amt_dec:.2f}" if ret_amt_dec is not None else None
        m_rs = re.search(r"/RS(\d+(?:\.\d{1,2})?)/", u)
        if not ret_amt and m_rs:
            rs_dec = _d_ex(m_rs.group(1), None)
            ret_amt = f"{rs_dec:.2f}" if rs_dec is not None else None
        instrument = "CHEQUE" if ("CHQ" in u or "CHEQUE" in u) else ("NACH_ECS" if ("NACH" in u or "ECS" in u or "RAZORPAY" in u or "CASHFREE" in u) else "ACH")
        return {
            "classification": "ACH_RETURN_CHARGE" if "ACH" in u else "RETURN_CHARGE",
            "status": "CONFIRMED",
            "instrument": instrument,
            "kind": "RETURN_CHARGE",
            "is_confirmed_bounce": True,
            "returned_amount": ret_amt,
            "reason": "ACH/NACH return charge",
            "confidence": 0.95,
        }

    # 3. Explicit NACH / ECS / ACH / Cheque return & mandate fail patterns
    if any(k in u for k in ("NACH RET", "NACH FAIL", "EMANCH/", "ECS/NACH RET")):
        return {
            "classification": "NACH_RETURN_INDICATOR",
            "status": "CONFIRMED",
            "instrument": "NACH_ECS",
            "kind": "RETURN_CHARGE" if "EMANCH/" in u else "RETURNED_INSTRUMENT",
            "is_confirmed_bounce": True,
            "returned_amount": None,
            "reason": "NACH return / failure",
            "confidence": 0.9,
        }

    if any(k in u for k in ("ECS RETURN", "ECS RET")):
        return {
            "classification": "ECS_RETURN_INDICATOR",
            "status": "CONFIRMED",
            "instrument": "NACH_ECS",
            "kind": "RETURNED_INSTRUMENT",
            "is_confirmed_bounce": True,
            "returned_amount": None,
            "reason": "ECS return indicator",
            "confidence": 0.9,
        }

    if any(k in u for k in ("ACH RETURN", "ECS/ACH RET", "ACH CHARGES TO TRANSFER")) or re.search(r"\bACH\s+RET\b", u):
        return {
            "classification": "ACH_RETURN_INDICATOR",
            "status": "CONFIRMED",
            "instrument": "ACH",
            "kind": "RETURN_CHARGE" if "CHG" in u or "CHARGE" in u else "RETURNED_INSTRUMENT",
            "is_confirmed_bounce": True,
            "returned_amount": None,
            "reason": "ACH return indicator",
            "confidence": 0.9,
        }

    if any(k in u for k in ("CHQ RET", "CHEQUE RET", "CHQ BOUNCE", "CHEQUE BOUNCE", "CLG RET")):
        return {
            "classification": "CHEQUE_RETURN_INDICATOR",
            "status": "CONFIRMED",
            "instrument": "CHEQUE",
            "kind": "RETURNED_INSTRUMENT",
            "is_confirmed_bounce": True,
            "returned_amount": tx.get("debit") if tx_type == "DEBIT" else tx.get("credit"),
            "reason": "Cheque return indicator",
            "confidence": 0.9,
        }

    if "MANDATE FAIL" in u or "MANDATE REJ" in u:
        return {
            "classification": "MANDATE_FAILURE",
            "status": "CONFIRMED",
            "instrument": "NACH_ECS",
            "kind": "MANDATE_FAILURE",
            "is_confirmed_bounce": True,
            "returned_amount": None,
            "reason": "Mandate failure",
            "confidence": 0.9,
        }

    if any(k in u for k in ("INSUFFICIENT FUNDS", "INSUF BAL", "INSUFFICIENT BAL", "ECS RET CH", "RETURN CHG")):
        return {
            "classification": "POSSIBLE_PAYMENT_FAILURE",
            "status": "CONFIRMED" if ("RET" in u or "CHG" in u or "FAIL" in u) else "UNCLEAR",
            "instrument": "NACH_ECS",
            "kind": "INSUFFICIENT_FUNDS",
            "is_confirmed_bounce": True,
            "returned_amount": None,
            "reason": "Insufficient funds / payment failure",
            "confidence": 0.85,
        }

    # Generic refund/reversal wording (credit reversals)
    if tx_type == "CREDIT" and any(k in u for k in ("REFUND", "REVERSAL", "/REV/")):
        return {
            "classification": "REVERSAL_WORDING",
            "status": "UNCLEAR",
            "instrument": tx.get("channel", "OTHER"),
            "kind": "REVERSAL_WORDING",
            "is_confirmed_bounce": False,
            "returned_amount": None,
            "reason": "Refund/reversal wording",
            "confidence": 0.5,
        }

    return None


def _detect_probable_salary_clusters(
    all_txs: List[Dict[str, Any]],
    confirmed_ids: set,
) -> List[Dict[str, Any]]:
    """
    Detect recurring non-salary-labelled credit clusters (e.g. month-end NEFT/IMPS credits
    from corporate/FI senders) WITHOUT promoting them to SALARY_CONFIRMED.
    Excludes self-transfers, refunds, MClick/payment gateways, explicit disbursals, and tiny amounts.
    """
    candidates_by_sender: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in all_txs:
        if t.get("id") in confirmed_ids or t.get("transaction_type") != "CREDIT":
            continue
        if t.get("is_self_transfer") or t.get("category") in ("REFUND_REVERSAL", "PAYMENT_GATEWAY", "CASH_DEPOSIT", "INTEREST", "INVESTMENT"):
            continue
        nar_u = (t.get("narration") or "").upper()
        if any(k in nar_u for k in ("DISBURS", "LOAN DISB", "LOAN CREDIT")):
            continue
        amt = _d_ex(t.get("credit"), ZERO) or ZERO
        if amt < Decimal("5000.00"):
            continue
        sender = (t.get("counterparty") or "").strip().upper()
        if not sender or len(sender) < 3 or sender == "UNKNOWN":
            continue
        candidates_by_sender[sender].append(t)

    probable_records: List[Dict[str, Any]] = []
    for sender, stxs in candidates_by_sender.items():
        if len(stxs) < 3:
            continue
        # Sub-cluster by similar monthly ticket size (~35% tolerance) so small reimbursements don't mask a regular monthly payout cluster!
        clusters: List[Tuple[Decimal, List[Dict[str, Any]]]] = []
        for x in sorted(stxs, key=lambda item: _d_ex(item["credit"], ZERO) or ZERO, reverse=True):
            amt = _d_ex(x["credit"], ZERO) or ZERO
            if amt < Decimal("5000.00"):
                continue
            placed = False
            for idx_c, (seed, c_list) in enumerate(clusters):
                if abs(amt - seed) <= seed * Decimal("0.35"):
                    c_list.append(x)
                    placed = True
                    break
            if not placed:
                clusters.append((amt, [x]))

        is_fi = any(k in sender for k in NON_PERSONAL_SALARY_KEYWORDS)
        for seed, main_band in clusters:
            by_month: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for x in main_band:
                if len(x.get("date") or "") >= 7:
                    by_month[x["date"][:7]].append(x)
            # Allow 2-month recurring cluster only for strong bank-rail transfers (NEFT/ACH/NACH/RTGS) >= 10,000 with tight consistency
            is_bank_rail = all((x.get("channel") or "").upper() in ("NEFT", "ACH", "NACH", "RTGS") for x in main_band)
            min_months = 2 if (is_bank_rail and seed >= Decimal("10000.00")) else 3
            if len(by_month) < min_months:
                continue
            if len(by_month) == 2:
                vals_2 = [float(_d_ex(x.get("credit"), ZERO) or ZERO) for x in main_band]
                if max(vals_2) > 0 and ((max(vals_2) - min(vals_2)) / max(vals_2)) > 0.10:
                    continue
            days = []
            for x in main_band:
                try:
                    days.append(datetime.strptime(x["date"][:10], "%Y-%m-%d").day)
                except Exception:
                    pass
            in_payroll_window = sum(1 for d in days if d >= 25 or d <= 10)
            if days and (in_payroll_window / len(days)) < 0.70:
                continue
            probable_records.append(
                {
                    "sender": sender,
                    "is_financial_institution": is_fi,
                    "status": "RECURRING_INCOME_UNVERIFIED" if is_fi else "SALARY_PROBABLE",
                    "txs": sorted(main_band, key=lambda x: x["date"]),
                    "months": sorted(by_month.keys()),
                }
            )
    return probable_records


def _summarize_salary_group(
    txs: List[Dict[str, Any]],
    all_txs: List[Dict[str, Any]],
    eod_series: List[Dict[str, str]],
    monthly_coverage_days: Optional[Dict[str, int]] = None,
    status_label: str = "SALARY_CONFIRMED",
) -> Dict[str, Any]:
    eod_by_date: Dict[str, Decimal] = {e["date"]: (_d_ex(e["balance"], ZERO) or ZERO) for e in eod_series}
    debits = [t for t in all_txs if t["transaction_type"] == "DEBIT"]

    def _parse_dt(s: str) -> Optional[date]:
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d").date()
        except Exception:
            return None

    def _extract_salary_month(nar: str, credit_dt: Optional[date]) -> Optional[str]:
        u = nar.upper()
        for mname, mnum in MONTH_NAME_MAP.items():
            m = re.search(rf"\b{mname}\b(?:\s*[-'/]?\s*(20\d{{2}}|\d{{2}}))?", u)
            if m:
                yr_raw = m.group(1)
                if yr_raw:
                    yr = int(yr_raw) if len(yr_raw) == 4 else 2000 + int(yr_raw)
                elif credit_dt:
                    yr = credit_dt.year
                else:
                    yr = 2026
                return f"{yr:04d}-{mnum:02d}"
        return credit_dt.strftime("%Y-%m") if credit_dt else None

    def _extract_employer(tx: Dict[str, Any]) -> Optional[str]:
        nar = (tx.get("narration") or "").strip()
        u = nar.upper()
        if re.match(r"^SALARY\s+[A-Z]+\s+\d{4}$", u):
            return None
        cp = (tx.get("counterparty") or "").strip()
        if cp and cp.upper() not in ("SALARY", "PAYROLL", "UNKNOWN"):
            clean = re.sub(r"\bSALARY\b", "", cp, flags=re.IGNORECASE).strip(" -:/")
            return clean or None
        return None

    records: List[Dict[str, Any]] = []
    employers: List[str] = []
    months_map: Dict[str, Decimal] = defaultdict(lambda: ZERO)
    credit_days: List[int] = []
    sal_day_bals: List[Decimal] = []
    post_1d_bals: List[Decimal] = []
    post_3d_bals: List[Decimal] = []
    post_7d_bals: List[Decimal] = []
    salary_reversals: List[Dict[str, Any]] = []

    sorted_sal = sorted(txs, key=lambda x: x["date"])
    for st in sorted_sal:
        amt = _d_ex(st["credit"], ZERO) or ZERO
        cdt = _parse_dt(st["date"])
        sal_month = _extract_salary_month(st["narration"], cdt)
        emp = _extract_employer(st)
        if emp:
            employers.append(emp)
        target_m = sal_month or (cdt.strftime("%Y-%m") if cdt else "UNKNOWN")
        months_map[target_m] += amt
        rev_amt = ZERO
        if cdt:
            credit_days.append(cdt.day)
            d0 = cdt.isoformat()
            d1 = date.fromordinal(cdt.toordinal() + 1).isoformat()
            d3 = date.fromordinal(cdt.toordinal() + 3).isoformat()
            d7 = date.fromordinal(cdt.toordinal() + 7).isoformat()
            if d0 in eod_by_date:
                sal_day_bals.append(eod_by_date[d0])
            elif st.get("balance") is not None:
                b_s = _d_ex(st["balance"], None)
                if b_s is not None:
                    sal_day_bals.append(b_s)
            if d1 in eod_by_date:
                post_1d_bals.append(eod_by_date[d1])
            if d3 in eod_by_date:
                post_3d_bals.append(eod_by_date[d3])
            if d7 in eod_by_date:
                post_7d_bals.append(eod_by_date[d7])

            for db in debits:
                db_dt = _parse_dt(db["date"])
                if db_dt and 0 <= (db_dt - cdt).days <= 5 and db["debit"] == st["credit"]:
                    rev_amt += _d_ex(db["debit"], ZERO) or ZERO
                    salary_reversals.append(
                        {
                            "salary_tx_id": st["id"],
                            "reversal_tx_id": db["id"],
                            "date": db["date"],
                            "amount": db["debit"],
                        }
                    )
                    break

        if rev_amt > ZERO and target_m in months_map:
            months_map[target_m] = max(ZERO, months_map[target_m] - rev_amt)

        records.append(
            {
                "transaction_id": st["id"],
                "source_page": st.get("source_page", 1),
                "channel": st.get("channel"),
                "salary_month": sal_month,
                "actual_credit_date": st["date"],
                "amount": f"{amt:.2f}",
                "employer": emp or "UNIDENTIFIED_GENERIC_LABEL",
                "narration": st["narration"],
                "confidence_reason": st.get("category_rule") or status_label.lower(),
            }
        )

    ordered_months = sorted(months_map.keys())
    monthly_vals = [months_map[m] for m in ordered_months]
    net_total_sal = _d_sum(monthly_vals)
    med = _d_median(monthly_vals)
    n_m = len(monthly_vals)
    last_3_slice = monthly_vals[-3:]
    last_6_slice = monthly_vals[-6:]
    last_3 = _d_mean(last_3_slice)
    last_6 = _d_mean(last_6_slice)
    cv = _d_cv_pct(monthly_vals)

    if credit_days:
        min_d, max_d = min(credit_days), max(credit_days)
        window = f"Day {min_d}" if min_d == max_d else f"Day {min_d} - Day {max_d}"
    else:
        window = None

    # Continuity & missing months check (skip trailing partial months where expected credit day hasn't occurred)
    missing_months: List[str] = []
    if len(ordered_months) >= 2:
        try:
            y0, m0 = map(int, ordered_months[0].split("-"))
            y1, m1 = map(int, ordered_months[-1].split("-"))
            cur_y, cur_m = y0, m0
            obs_set = set(ordered_months)
            med_day = int(sorted(credit_days)[len(credit_days) // 2]) if credit_days else 28
            while (cur_y, cur_m) <= (y1, m1):
                mk = f"{cur_y:04d}-{cur_m:02d}"
                if mk not in obs_set:
                    cov = (monthly_coverage_days or {}).get(mk, 31)
                    if cov >= med_day:
                        missing_months.append(mk)
                cur_m += 1
                if cur_m > 12:
                    cur_m = 1
                    cur_y += 1
        except Exception:
            pass

    unique_employers = sorted(set(employers))
    if unique_employers:
        is_fi = any(any(k in e.upper() for k in NON_PERSONAL_SALARY_KEYWORDS) for e in unique_employers)
        emp_status = "UNVERIFIED_FINANCIAL_ENTITY" if is_fi else "STATEMENT_EMPLOYER_NAME"
        primary_emp = unique_employers[0]
    else:
        emp_status = "GENERIC_SALARY_LABEL"
        primary_emp = None

    sal_avg_bal = _d_mean(sal_day_bals)
    p1_avg_bal = _d_mean(post_1d_bals)
    p3_avg_bal = _d_mean(post_3d_bals)
    p7_avg_bal = _d_mean(post_7d_bals)

    def _pct_rel(num: Optional[Decimal], den: Optional[Decimal], deplete: bool = False) -> Optional[str]:
        if num is None or den is None or den <= ZERO:
            return None
        val = ((den - num) / den * HUNDRED) if deplete else (num / den * HUNDRED)
        return f"{val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"

    return {
        "status": status_label,
        "description": f"{len(sorted_sal)} {status_label.lower()} credit(s) totalling {net_total_sal:.2f} across {n_m} month(s).",
        "count": len(sorted_sal),
        "months_observed": n_m,
        "total": f"{net_total_sal:.2f}",
        "months": ordered_months,
        "latest_net_salary": f"{monthly_vals[-1]:.2f}" if monthly_vals else None,
        "last_3_credits": records[-3:],
        "last_6_credits": records[-6:],
        "monthly_median": f"{med:.2f}" if med is not None else None,
        "last_3_average": f"{last_3:.2f}" if last_3 is not None else None,
        "last_3_months_used": len(last_3_slice),
        "last_6_average": f"{last_6:.2f}" if last_6 is not None else None,
        "last_6_months_used": len(last_6_slice),
        "insufficient_history_for_3m": n_m < 3,
        "insufficient_history_for_6m": n_m < 6,
        "min_salary": f"{min(monthly_vals):.2f}" if monthly_vals else None,
        "max_salary": f"{max(monthly_vals):.2f}" if monthly_vals else None,
        "variation_cv_pct": f"{cv:.2f}",
        "frequency": "MONTHLY" if n_m >= 2 else "INSUFFICIENT_DATA",
        "expected_credit_window": window,
        "continuity": "CONTINUOUS" if not missing_months else "GAPS_DETECTED",
        "missing_expected_months": missing_months,
        "employer_name": primary_emp,
        "employer_verification_status": emp_status,
        "employer_verified_externally": False,
        "multiple_sources_detected": len(unique_employers) > 1,
        "sources_count": max(1, len(unique_employers)),
        "sources": unique_employers if unique_employers else ["Generic SALARY narration"],
        "salary_reversals": salary_reversals,
        "salary_day_avg_balance": f"{sal_avg_bal:.2f}" if sal_avg_bal is not None else None,
        "post_salary_1d_avg_balance": f"{p1_avg_bal:.2f}" if p1_avg_bal is not None else None,
        "post_salary_3d_avg_balance": f"{p3_avg_bal:.2f}" if p3_avg_bal is not None else None,
        "post_salary_7d_avg_balance": f"{p7_avg_bal:.2f}" if p7_avg_bal is not None else None,
        "post_salary_1d_retention_pct": _pct_rel(p1_avg_bal, sal_avg_bal, False),
        "post_salary_3d_depletion_pct": _pct_rel(p3_avg_bal, sal_avg_bal, True),
        "post_salary_7d_depletion_pct": _pct_rel(p7_avg_bal, sal_avg_bal, True),
        "post_salary_3d_retention_pct": _pct_rel(p3_avg_bal, sal_avg_bal, False),
        "post_salary_7d_retention_pct": _pct_rel(p7_avg_bal, sal_avg_bal, False),
        "records": records,
        "evidence": [
            {
                "transaction_id": st["id"],
                "date": st["date"],
                "amount": st["credit"],
                "type": "CREDIT",
                "source_page": st.get("source_page", 1),
                "narration": st["narration"],
            }
            for st in sorted_sal[:24]
        ],
    }


def analyze_salary_intelligence(
    salary_txs: List[Dict[str, Any]],
    all_txs: List[Dict[str, Any]],
    eod_series: List[Dict[str, str]],
    monthly_coverage_days: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Build bank-independent salary underwriting intelligence keeping
    confirmed salary strictly separate from probable/unverified recurring income.
    """
    confirmed_ids = {t["id"] for t in salary_txs}
    probable_clusters = _detect_probable_salary_clusters(all_txs, confirmed_ids)

    probable_summary: Optional[Dict[str, Any]] = None
    if probable_clusters:
        # Pick highest total recurring month-end/start cluster for probable summary
        best_cl = max(
            probable_clusters,
            key=lambda cl: _d_sum([_d_ex(x["credit"], ZERO) or ZERO for x in cl["txs"]]),
        )
        probable_summary = _summarize_salary_group(
            best_cl["txs"],
            all_txs,
            eod_series,
            monthly_coverage_days=monthly_coverage_days,
            status_label=best_cl["status"],
        )

    if not salary_txs:
        empty_res = {
            "status": probable_summary["status"] if probable_summary else "NONE_IDENTIFIED",
            "underwriting_status": probable_summary["status"] if probable_summary else "INSUFFICIENT_EVIDENCE",
            "description": (
                probable_summary["description"]
                if probable_summary
                else "No explicit or probable recurring salary credits were identified."
            ),
            "count": 0,
            "total": "0.00",
            "months": [],
            "latest_net_salary": None,
            "last_3_credits": [],
            "last_6_credits": [],
            "monthly_median": None,
            "last_3_average": None,
            "last_6_average": None,
            "min_salary": None,
            "max_salary": None,
            "variation_cv_pct": None,
            "expected_credit_window": None,
            "continuity": None,
            "missing_expected_months": [],
            "employer_name": None,
            "employer_verification_status": "NONE_IDENTIFIED",
            "employer_verified_externally": False,
            "multiple_sources_detected": False,
            "sources_count": 0,
            "sources": [],
            "salary_reversals": [],
            "salary_day_avg_balance": None,
            "post_salary_1d_avg_balance": None,
            "post_salary_3d_avg_balance": None,
            "post_salary_7d_avg_balance": None,
            "post_salary_1d_retention_pct": None,
            "post_salary_3d_depletion_pct": None,
            "post_salary_7d_depletion_pct": None,
            "post_salary_3d_retention_pct": None,
            "post_salary_7d_retention_pct": None,
            "records": [],
            "evidence": [],
            "confirmed_salary": None,
            "probable_salary": probable_summary,
        }
        return empty_res

    confirmed_summary = _summarize_salary_group(
        salary_txs,
        all_txs,
        eod_series,
        monthly_coverage_days=monthly_coverage_days,
        status_label="SALARY_CONFIRMED",
    )
    # Keep top-level status "DETECTED" for existing schema consumers AND expose "underwriting_status"
    out = dict(confirmed_summary)
    out["status"] = "DETECTED"
    out["underwriting_status"] = "SALARY_CONFIRMED"
    out["confirmed_salary"] = confirmed_summary
    out["probable_salary"] = probable_summary
    return out


def analyze_average_bank_balance(
    eod_series: List[Dict[str, str]],
    tx_by_date: Dict[date, List[Dict[str, Any]]],
    monthly_list: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute Average Bank Balance (ABB) metrics using exact Decimal arithmetic."""
    if not eod_series:
        return {
            "transaction_day_average_balance": "0.00",
            "median_daily_balance": "0.00",
            "average_monthly_balance": "0.00",
            "abb_5_10_15_20_25": "0.00",
            "month_end_average_balance": "0.00",
            "balance_volatility_cv_pct": "0.00",
            "balance_trend": "INSUFFICIENT_DATA",
            "consecutive_low_balance_days": 0,
            "monthly_abb_breakdown": [],
        }

    eod_map: Dict[str, Decimal] = {e["date"]: (_d_ex(e["balance"], ZERO) or ZERO) for e in eod_series}
    all_vals = [_d_ex(e["balance"], ZERO) or ZERO for e in eod_series]
    median_daily = _d_median(all_vals) or ZERO

    # Longest consecutive days below 1,000.00
    max_consec_low = 0
    cur_consec = 0
    low_thresh = Decimal("1000.00")
    for b in all_vals:
        if b < low_thresh:
            cur_consec += 1
            if cur_consec > max_consec_low:
                max_consec_low = cur_consec
        else:
            cur_consec = 0

    tx_day_vals = [
        eod_map[dt.isoformat()]
        for dt in sorted(tx_by_date.keys())
        if dt.isoformat() in eod_map
    ]
    tx_day_avg = _d_mean(tx_day_vals) or _d_mean(all_vals) or ZERO

    monthly_adbs = [_d_ex(m["average_daily_balance"], ZERO) or ZERO for m in monthly_list if m.get("average_daily_balance") is not None]
    amb = _d_mean(monthly_adbs) or _d_mean(all_vals) or ZERO
    month_end_vals = [_d_ex(m["closing_balance"], ZERO) or ZERO for m in monthly_list if m.get("closing_balance") is not None]
    month_end_avg = _d_mean(month_end_vals) or ZERO

    snapshot_vals: List[Decimal] = []
    monthly_abb: List[Dict[str, Any]] = []
    for m in monthly_list:
        mkey = m["month"]
        snaps: Dict[str, Optional[Decimal]] = {}
        m_snap_nums: List[Decimal] = []
        for day in (5, 10, 15, 20, 25):
            d_key = f"{mkey}-{day:02d}"
            val = eod_map.get(d_key)
            snaps[f"eod_{day}"] = val
            if val is not None:
                m_snap_nums.append(val)
                snapshot_vals.append(val)
        m_snap_mean = _d_mean(m_snap_nums)
        monthly_abb.append(
            {
                "month": mkey,
                "label": m["label"],
                "adb": m["average_daily_balance"],
                "abb_5_dates": f"{m_snap_mean:.2f}" if m_snap_mean is not None else None,
                "eod_5th": f"{snaps['eod_5']:.2f}" if snaps["eod_5"] is not None else None,
                "eod_10th": f"{snaps['eod_10']:.2f}" if snaps["eod_10"] is not None else None,
                "eod_15th": f"{snaps['eod_15']:.2f}" if snaps["eod_15"] is not None else None,
                "eod_20th": f"{snaps['eod_20']:.2f}" if snaps["eod_20"] is not None else None,
                "eod_25th": f"{snaps['eod_25']:.2f}" if snaps["eod_25"] is not None else None,
                "closing_balance": m["closing_balance"],
            }
        )

    abb_5_dates = _d_mean(snapshot_vals) or _d_mean(all_vals) or ZERO
    cv = _d_cv_pct(all_vals)

    if len(monthly_adbs) >= 2:
        half = len(monthly_adbs) // 2
        first_half = _d_mean(monthly_adbs[:half]) or ZERO
        second_half = _d_mean(monthly_adbs[half:]) or ZERO
        if first_half > ZERO and (second_half - first_half) / first_half > Decimal("0.15"):
            trend = "IMPROVING"
        elif first_half > ZERO and (second_half - first_half) / first_half < Decimal("-0.15"):
            trend = "DECLINING"
        else:
            trend = "STABLE"
    else:
        trend = "STABLE"

    return {
        "transaction_day_average_balance": f"{tx_day_avg:.2f}",
        "median_daily_balance": f"{median_daily:.2f}",
        "average_monthly_balance": f"{amb:.2f}",
        "abb_5_10_15_20_25": f"{abb_5_dates:.2f}",
        "month_end_average_balance": f"{month_end_avg:.2f}",
        "balance_volatility_cv_pct": f"{cv:.2f}",
        "balance_trend": trend,
        "consecutive_low_balance_days": max_consec_low,
        "monthly_abb_breakdown": monthly_abb,
    }
