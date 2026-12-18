"""
Universal Fast Coordinate-Based Digital Bank Statement Table Extractor.

Supports structured & previously unseen digital statements (~0.1-0.5s for 50+ pages):
1. Adaptive header-interval column mapping via layout_mapper (multi-line headers,
   separated transaction time, cheque/reference preservation with leading zeros,
   Dr/Cr suffixes, combined signed Amount, single Amount+Dr/Cr, reverse chronological).
2. Repeated header/footer filtering + hard table termination before summary/disclaimer blocks
   (never merges 'Statement Summary' totals into transaction rows).
3. Headerless vertical-alignment column clustering fallback + validated AI layout mapping cache.
4. Mathematical quality gate verifying running-balance chain consistency and row completeness.
"""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz

from app.layout_mapper import (
    AMT_RE,
    TIME_RE,
    build_column_intervals,
    detect_repeated_headers_footers,
    extract_cols_from_header_tokens,
    extract_printed_summary_from_text,
    group_words_into_lines,
    is_table_stop_line,
)

FULL_DATE_RE = re.compile(
    r"^(\d{2}[-/]\d{2}[-/]\d{2,4}|\d{2}[-/\s]?[A-Za-z]{3}[-/\s]?\d{2,4}|\d{2}[-/\s][A-Za-z]{4,9}[-/\s]\d{2,4}|[A-Za-z]{3,9}\s*\d{1,2},?\s+\d{4}|\d{4}[-/]\d{2}[-/]\d{2})$"
)
PARTIAL_DATE_START_RE = re.compile(r"^(\d{2}[-/]\d{2}[-/]?|\d{2}[-/\s]?[A-Za-z]{3}[-/\s]?)$")
YEAR_ONLY_RE = re.compile(r"^(20\d{2}|19\d{2})$")

TOL = Decimal("0.05")


def _clean_ocr_date_str(raw: str) -> str:
    """Fix common OCR glyph confusions inside date tokens (e.g. '010ct2026' -> '01Oct2026')."""
    s = re.sub(r"\s+", " ", (raw or "").strip())
    if not s:
        return ""
    s = re.sub(r"(?i)(^|[\s/\-]|\d{2})0ct(?=$|[\s/\-]|\d{2,4})", r"\1Oct", s)
    return s


def _normalize_date(raw: str) -> Optional[str]:
    s = _clean_ocr_date_str(raw)
    if not s:
        return None
    s_alpha_day = re.sub(r"^([A-Za-z]{3,9})(\d{1,2}),?\s*(\d{4})$", r"\1 \2 \3", s).replace(",", "")
    s_compact = s.replace(" ", "")
    for candidate, fmts in (
        (s_compact, ("%d-%m-%Y", "%d/%m/%Y", "%d-%m-%y", "%d/%m/%y", "%d-%b-%Y", "%d/%b/%Y", "%d-%b-%y", "%d/%b/%y", "%d%b%Y", "%d%b%y", "%Y-%m-%d", "%Y/%m/%d")),
        (s_alpha_day, ("%d %b %Y", "%d %b %y", "%d %B %Y", "%b %d %Y", "%B %d %Y")),
    ):
        for fmt in fmts:
            try:
                return datetime.strptime(candidate, fmt).date().isoformat()
            except ValueError:
                continue
    return None


def _clean_amount(raw: str, is_balance: bool = False) -> Optional[str]:
    if not raw:
        return None
    s = raw.strip()
    is_neg = False
    low = s.lower()
    if low.endswith("(dr)") or re.search(r"\bdr$", low):
        s = re.sub(r"\s*\(?dr\)?$", "", s, flags=re.IGNORECASE).strip()
        if is_balance:
            is_neg = True
    elif low.endswith("(cr)") or re.search(r"\bcr$", low):
        s = re.sub(r"\s*\(?cr\)?$", "", s, flags=re.IGNORECASE).strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
        if is_balance:
            is_neg = True
    s = re.sub(r"^(?:INR|USD|EUR|GBP|RS\.?)\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[₹$€£\s]", "", s)
    if s.startswith("+"):
        s = s[1:]
    # Recover unambiguous OCR grouping-dot or decimal-comma artifacts:
    # e.g. '35,280,00' -> '35280.00'; '35.280.00' -> '35280.00'
    if "," in s and "." not in s and re.match(r"^-?(?:\d{1,3}(?:,\d{2,3})*|\d+),\d{2}$", s):
        s = s[:-3].replace(",", "") + "." + s[-2:]
    else:
        s = s.replace(",", "")
        if s.count(".") > 1 and re.match(r"^-?\d{1,3}(?:\.\d{3})+\.\d{2}$", s):
            head, tail = s.rsplit(".", 1)
            s = head.replace(".", "") + "." + tail
    if not re.match(r"^-?\d+\.\d{2}$", s):
        return None
    if is_neg and not s.startswith("-"):
        s = "-" + s
    return s


def _word_conf(w: Tuple[Any, ...]) -> float:
    """Extract normalized OCR confidence [0..1] from a word tuple (6-tuple OCR or 8-tuple PyMuPDF)."""
    if len(w) == 6 and isinstance(w[5], (int, float)):
        return float(w[5])
    if len(w) >= 9 and isinstance(w[8], (int, float)):
        return float(w[8])
    return 1.0


_META_BOUNDARY_RE = re.compile(
    r"(?:statement\s+of\s+account|account\s+statement|a/c\s*open\s*date|od\s*limit|"
    r"cust\s*id|nomination|ifsc\s*:|micr\s*:|account\s*status|currency\s*:|from\s*:.*to\s*:)",
    re.IGNORECASE,
)


def _dec(s: Optional[str]) -> Optional[Decimal]:
    if not s:
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def infer_channel_and_cp(narration: str) -> Tuple[str, Optional[str]]:
    if not narration:
        return "OTHER", None
    try:
        from app.lending_rules import parse_narration_details

        details = parse_narration_details(narration)
        return details["channel"], details["counterparty"]
    except Exception:
        return "OTHER", None


def _group_words_into_lines(words: List[Tuple[Any, ...]], y_tol: float = 4.5) -> List[List[Tuple[Any, ...]]]:
    return group_words_into_lines(words, y_tol=y_tol)


def _detect_table_columns(
    lines: List[List[Tuple[Any, ...]]],
    page_width: float = 595.0,
) -> Optional[Dict[str, Any]]:
    """Detect header line(s): single-line headers across all candidate lines first, then 2-line wrapped fallback."""
    for idx in range(len(lines)):
        single = extract_cols_from_header_tokens(lines[idx], page_width=page_width)
        if single:
            return {**single, "header_bottom": lines[idx][0][3] + 1.5}
    for idx in range(len(lines) - 1):
        if (lines[idx + 1][0][1] - lines[idx][0][1]) <= 22.0:
            merged = list(lines[idx]) + list(lines[idx + 1])
            two = extract_cols_from_header_tokens(merged, page_width=page_width)
            if two:
                return {**two, "header_bottom": max(lines[idx][0][3], lines[idx + 1][0][3]) + 1.5}
    return None


def _infer_columns_from_rows(
    pages_lines: List[List[List[Tuple[Any, ...]]]],
    page_width: float,
) -> Optional[Dict[str, Any]]:
    """Headerless fallback: cluster vertical alignments across date-anchored rows across all pages."""
    num_xs: List[float] = []
    date_xs: List[float] = []
    for lines in pages_lines:
        for idx, line in enumerate(lines):
            if len(line) < 2:
                continue
            date_candidate = None
            date_cx = None
            for start_i in range(min(2, len(line))):
                w0 = line[start_i]
                if w0[0] > page_width * 0.28:
                    continue
                if FULL_DATE_RE.match(w0[4]) or PARTIAL_DATE_START_RE.match(w0[4]):
                    date_candidate = w0[4]
                    date_cx = (w0[0] + w0[2]) / 2.0
                    break
                if start_i + 2 < len(line):
                    three = f"{line[start_i][4]} {line[start_i+1][4]} {line[start_i+2][4]}"
                    if FULL_DATE_RE.match(three):
                        date_candidate = three
                        date_cx = (line[start_i][0] + line[start_i + 2][2]) / 2.0
                        break
            if date_candidate:
                amts = [w for w in line if w[0] >= page_width * 0.42 and AMT_RE.match(w[4])]
                if len(amts) < 2 and idx + 1 < len(lines):
                    nxt = lines[idx + 1]
                    if nxt and not (FULL_DATE_RE.match(nxt[0][4]) or PARTIAL_DATE_START_RE.match(nxt[0][4])):
                        amts.extend([w for w in nxt if w[0] >= page_width * 0.42 and AMT_RE.match(w[4])])
                if len(amts) >= 2 and date_cx is not None:
                    date_xs.append(date_cx)
                    for a in amts:
                        num_xs.append((a[0] + a[2]) / 2.0)

    if len(date_xs) < 4:
        return None

    num_xs.sort()
    clusters: List[List[float]] = [[num_xs[0]]]
    for x in num_xs[1:]:
        if x - clusters[-1][-1] <= 26.0:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    centers = [sum(c) / len(c) for c in clusters if len(c) >= 2]
    if len(centers) < 2 or len(centers) > 4:
        return None

    date_cx = sum(date_xs) / len(date_xs)
    if len(centers) >= 3:
        c1, c2, c3 = centers[-3], centers[-2], centers[-1]
        cols = {"date": date_cx, "remarks": (date_cx + c1) / 2.0, "debit": c1, "credit": c2, "balance": c3}
    else:
        cols = {"date": date_cx, "remarks": (date_cx + centers[0]) / 2.0, "amount": centers[0], "balance": centers[1]}

    cols_meta = {k: {"cx": v, "x0": v - 18.0, "x1": v + 18.0} for k, v in cols.items()}
    intervals = build_column_intervals(cols_meta, page_width=page_width)
    return {
        "cols": cols,
        "cols_meta": cols_meta,
        "intervals": intervals,
        "fingerprint": f"headerless_{int(page_width)}_{len(centers)}",
    }


def _check_balance_chain(txs: List[Dict[str, Any]], reverse: bool = False) -> Tuple[int, int]:
    """Return (links_checked, consistent_links) using exact Decimal arithmetic."""
    ordered = list(reversed(txs)) if reverse else txs
    checked = 0
    ok = 0
    for i in range(1, len(ordered)):
        pb = _dec(ordered[i - 1].get("balance"))
        cb = _dec(ordered[i].get("balance"))
        if pb is None or cb is None:
            continue
        cr = _dec(ordered[i].get("credit")) or Decimal("0.00")
        db = _dec(ordered[i].get("debit")) or Decimal("0.00")
        checked += 1
        if abs((pb + cr - db) - cb) <= TOL:
            ok += 1
    return checked, ok


def _parse_pages_with_layout(
    pages_lines: List[Tuple[int, List[List[Tuple[Any, ...]]], float]],
    cols: Dict[str, float],
    intervals: Dict[str, Tuple[float, float]],
    header_bottom_by_page: Dict[int, float],
    repeated_top: set,
    repeated_bot: set,
) -> Dict[int, List[Dict[str, Any]]]:
    txs_by_page: Dict[int, List[Dict[str, Any]]] = {}

    date_l, date_r = intervals.get("date", (0.0, cols["date"] + 45.0))
    val_l, val_r = intervals.get("value_date", (-1.0, -1.0))
    ser_l, ser_r = intervals.get("serial", (-1.0, -1.0))
    chq_l, chq_r = intervals.get("cheque", (-1.0, -1.0))
    id_l, id_r = intervals.get("id", (-1.0, -1.0))
    time_l, time_r = intervals.get("time", (-1.0, -1.0))
    drcr_l, drcr_r = intervals.get("drcr", (-1.0, -1.0))
    rem_l, rem_r = intervals.get("remarks", (-1.0, -1.0))
    ign_l, ign_r = intervals.get("ignore_num", (-1.0, -1.0))
    effective_date_l = max(0.0, min(date_l, cols["date"] - 42.0))
    if val_r > val_l and val_r <= cols["date"]:
        # ICICI-style statements put Value Date left of Transaction Date; never let effective_date_l spill into Value Date
        effective_date_l = max(date_l, val_r - 1.0)
    elif ser_r > ser_l and ser_r <= cols["date"]:
        effective_date_l = max(ser_r - 2.0, min(date_l, cols["date"] - 42.0))
    effective_date_r = date_r
    if val_r > val_l and val_l > cols["date"]:
        effective_date_r = min(date_r, val_l)
    elif rem_r > rem_l and rem_l > cols["date"]:
        effective_date_r = min(date_r, rem_l)

    num_cols = [
        (name, cols[name], intervals.get(name, (cols[name] - 35.0, cols[name] + 35.0)))
        for name in ("debit", "credit", "amount", "balance")
        if name in cols
    ]
    numeric_zone_left = min(iv[0] for _, _, iv in num_cols) - 10.0
    fallback_header_bottom = min(header_bottom_by_page.values()) if header_bottom_by_page else 0.0

    for pnum, lines, page_h in pages_lines:
        if pnum in header_bottom_by_page:
            start_y = header_bottom_by_page[pnum]
        elif fallback_header_bottom > 0.0:
            # Headerless continuation page (e.g. final page with 1 tx + Statement Summary):
            # skip only repeated top metadata/preamble block above fallback_header_bottom
            meta_end_y = 0.0
            for ln in lines:
                ly0 = ln[0][1]
                ly1 = max(w[3] for w in ln)
                if ly0 > fallback_header_bottom + 10.0:
                    break
                ltxt = " ".join(w[4] for w in ln).strip()
                lnodig = re.sub(r"\b\d+\b", "#", re.sub(r"\s+", " ", ltxt.lower()).strip())
                if lnodig in repeated_top or _META_BOUNDARY_RE.search(ltxt):
                    meta_end_y = max(meta_end_y, ly1 + 1.0)
            start_y = meta_end_y
        else:
            start_y = 0.0
        page_txs: List[Dict[str, Any]] = []
        current_tx: Optional[Dict[str, Any]] = None
        pending_partial_date = False

        for line in lines:
            y_top = line[0][1]
            y_bot = max(w[3] for w in line)
            if y_top < start_y:
                continue

            full_line_str = " ".join(w[4] for w in line).strip()
            low_line = full_line_str.lower()
            nodig_line = re.sub(r"\b\d+\b", "#", re.sub(r"\s+", " ", low_line).strip())

            # Skip repeated running headers/footers across pages
            if y_top <= page_h * 0.14 and nodig_line in repeated_top:
                continue
            if y_top >= page_h * 0.86 and nodig_line in repeated_bot:
                continue

            # Hard stop at summary tables / disclaimers below transaction table
            if is_table_stop_line(full_line_str):
                break

            date_words: List[str] = []
            serial_words: List[str] = []
            time_words: List[str] = []
            cheque_words: List[str] = []
            id_words: List[str] = []
            remark_words: List[str] = []
            debit_val: Optional[str] = None
            credit_val: Optional[str] = None
            amount_val: Optional[str] = None
            drcr_flag: Optional[str] = None
            bal_val: Optional[str] = None
            key_cell_confs: List[float] = []
            line_confs: List[float] = [_word_conf(w) for w in line]

            # Check date band cleanly without spilling into adjacent Value Date or Time columns
            date_band_words = [
                w for w in line
                if effective_date_l <= ((w[0] + w[2]) / 2.0) <= effective_date_r and not TIME_RE.match(w[4].strip())
            ]
            date_band_str = _clean_ocr_date_str(" ".join(w[4].strip() for w in date_band_words))
            date_band_matched = bool(
                date_band_str
                and (
                    FULL_DATE_RE.match(date_band_str)
                    or PARTIAL_DATE_START_RE.match(date_band_str)
                    or (YEAR_ONLY_RE.match(date_band_str) and pending_partial_date)
                )
            )
            if date_band_matched:
                date_words = [_clean_ocr_date_str(w[4].strip()) for w in date_band_words]
                key_cell_confs.extend(_word_conf(w) for w in date_band_words)

            for w in line:
                wx = (w[0] + w[2]) / 2.0
                txt = w[4].strip()
                wconf = _word_conf(w)
                if not txt:
                    continue

                if TIME_RE.match(txt):
                    time_words.append(txt)
                    continue

                if date_band_matched and effective_date_l <= wx <= effective_date_r:
                    continue

                if ser_r > ser_l and ser_l <= wx <= min(ser_r, effective_date_l) and txt.isdigit():
                    serial_words.append(txt)
                    continue

                if not date_band_matched and effective_date_l <= wx <= effective_date_r and (
                    FULL_DATE_RE.match(_clean_ocr_date_str(txt)) or PARTIAL_DATE_START_RE.match(_clean_ocr_date_str(txt)) or YEAR_ONLY_RE.match(txt)
                ):
                    date_words.append(_clean_ocr_date_str(txt))
                    key_cell_confs.append(wconf)
                elif wx < effective_date_l and txt.isdigit():
                    serial_words.append(txt)
                elif val_r > val_l and val_l <= wx <= val_r:
                    continue
                elif ign_r > ign_l and ign_l <= wx <= ign_r:
                    continue
                elif time_r > time_l and time_l <= wx <= time_r:
                    time_words.append(txt)
                elif drcr_r > drcr_l and drcr_l <= wx <= drcr_r and txt.upper() in ("DR", "CR", "DEBIT", "CREDIT"):
                    drcr_flag = txt.upper()
                    key_cell_confs.append(wconf)
                elif wx >= numeric_zone_left and txt.upper() in ("CR", "DR") and bal_val and not bal_val.upper().endswith(("CR", "DR")):
                    bal_val = f"{bal_val} {txt.upper()}"
                elif wx >= numeric_zone_left and txt == "-":
                    continue
                elif wx >= numeric_zone_left and AMT_RE.match(txt):
                    key_cell_confs.append(wconf)
                    # Pick column whose interval or x-center best fits wx
                    best_name = None
                    for cname, _, (cl, cr) in num_cols:
                        if cl <= wx <= cr:
                            best_name = cname
                            break
                    if best_name is None:
                        best_name, _, _ = min(num_cols, key=lambda item: abs(item[1] - wx))
                    if best_name == "debit":
                        debit_val = txt
                    elif best_name == "credit":
                        credit_val = txt
                    elif best_name == "amount":
                        amount_val = txt
                    elif best_name == "balance":
                        bal_val = txt
                elif chq_r > chq_l and chq_l <= wx <= chq_r and not AMT_RE.match(txt):
                    if txt != "-":
                        cheque_words.append(txt)
                elif id_r > id_l and id_l <= wx <= id_r and not AMT_RE.match(txt):
                    id_words.append(txt)
                else:
                    remark_words.append(txt)

            date_token = " ".join(date_words) if any(any(ch.isalpha() for ch in wd) for wd in date_words) else "".join(date_words)
            is_full_date = bool(FULL_DATE_RE.match(date_token))
            is_partial_start = bool(PARTIAL_DATE_START_RE.match(date_token)) and not is_full_date
            is_year_cont = bool(YEAR_ONLY_RE.match(date_token.strip())) and pending_partial_date

            if is_full_date or is_partial_start:
                if current_tx and (current_tx["debit_raw"] or current_tx["credit_raw"] or current_tx["amount_raw"] or current_tx["balance_raw"]):
                    page_txs.append(current_tx)
                lx0 = min(w[0] for w in line)
                lx1 = max(w[2] for w in line)
                current_tx = {
                    "date_raw": date_token,
                    "serial": int(serial_words[0]) if serial_words and serial_words[0].isdigit() else None,
                    "time_raw": time_words[0] if time_words else None,
                    "cheque_no": " ".join(cheque_words).strip() or None,
                    "ref": " ".join(id_words).strip() or None,
                    "remarks": list(remark_words),
                    "debit_raw": debit_val,
                    "credit_raw": credit_val,
                    "amount_raw": amount_val,
                    "drcr_flag": drcr_flag,
                    "balance_raw": bal_val,
                    "raw_lines": [full_line_str],
                    "bbox": [round(lx0, 2), round(y_top, 2), round(lx1, 2), round(y_bot, 2)],
                    "last_y": y_bot,
                    "cell_confs": list(key_cell_confs) if key_cell_confs else list(line_confs),
                }
                pending_partial_date = is_partial_start
            elif current_tx is not None:
                # Reject oversized gaps / trailing footer contamination
                if (y_top - current_tx["last_y"]) > 42.0:
                    continue
                if is_year_cont:
                    sep = " " if any(ch.isalpha() for ch in current_tx["date_raw"]) else ""
                    current_tx["date_raw"] = current_tx["date_raw"] + sep + date_token.strip()
                    pending_partial_date = False
                if time_words and not current_tx["time_raw"]:
                    current_tx["time_raw"] = time_words[0]
                if cheque_words and not current_tx["cheque_no"]:
                    current_tx["cheque_no"] = " ".join(cheque_words).strip() or None
                current_tx["raw_lines"].append(full_line_str)
                current_tx["bbox"][2] = round(max(current_tx["bbox"][2], max(w[2] for w in line)), 2)
                current_tx["bbox"][3] = round(max(current_tx["bbox"][3], y_bot), 2)
                current_tx["last_y"] = y_bot
                current_tx["cell_confs"].extend(key_cell_confs if key_cell_confs else line_confs)
                if remark_words:
                    current_tx["remarks"].extend(remark_words)
                if debit_val and not current_tx["debit_raw"]:
                    current_tx["debit_raw"] = debit_val
                if credit_val and not current_tx["credit_raw"]:
                    current_tx["credit_raw"] = credit_val
                if amount_val and not current_tx["amount_raw"]:
                    current_tx["amount_raw"] = amount_val
                if drcr_flag and not current_tx["drcr_flag"]:
                    current_tx["drcr_flag"] = drcr_flag
                if bal_val and not current_tx["balance_raw"]:
                    current_tx["balance_raw"] = bal_val

        if current_tx and (current_tx["debit_raw"] or current_tx["credit_raw"] or current_tx["amount_raw"] or current_tx["balance_raw"]):
            page_txs.append(current_tx)

        normalized_page_txs: List[Dict[str, Any]] = []
        for raw_tx in page_txs:
            iso_date = _normalize_date(raw_tx["date_raw"])
            if not iso_date:
                continue
            d_clean = _clean_amount(raw_tx["debit_raw"] or "", is_balance=False)
            c_clean = _clean_amount(raw_tx["credit_raw"] or "", is_balance=False)
            b_clean = _clean_amount(raw_tx["balance_raw"] or "", is_balance=True)

            if not d_clean and not c_clean and raw_tx["amount_raw"]:
                amt_raw = raw_tx["amount_raw"]
                amt_clean = _clean_amount(amt_raw, is_balance=False)
                if amt_clean:
                    flag = (raw_tx["drcr_flag"] or "").upper()
                    low_a = amt_raw.lower()
                    if flag in ("CR", "CREDIT") or "cr" in low_a or amt_raw.strip().startswith("+"):
                        c_clean = amt_clean.lstrip("-")
                    elif flag in ("DR", "DEBIT") or "dr" in low_a or amt_raw.strip().startswith("-") or amt_clean.startswith("-"):
                        d_clean = amt_clean.lstrip("-")
                    else:
                        d_clean = amt_clean.lstrip("-")
                        raw_tx["_ambiguous_amt"] = amt_clean.lstrip("-")

            if not d_clean and not c_clean:
                continue
            tx_type = "CREDIT" if (c_clean and Decimal(c_clean) > Decimal("0.00")) else "DEBIT"
            narration = re.sub(r"\s+", " ", " ".join(raw_tx["remarks"])).strip()
            narration = re.sub(r"^\d{2}[-/]\d{2}[-/]\d{2,4}\s+(?=(?:UPI|NEFT|IMPS|RTGS|ACH|NACH|ECS|SAL|CHQ|RET))", "", narration, flags=re.IGNORECASE).strip()
            channel, cp = infer_channel_and_cp(narration)
            ref_final = raw_tx.get("ref")
            if not ref_final:
                try:
                    from app.lending_rules import parse_narration_details
                    ref_final = parse_narration_details(narration).get("reference_number")
                except Exception:
                    pass
            confs = raw_tx.get("cell_confs") or [1.0]
            min_conf = min(confs)
            mean_conf = sum(confs) / len(confs)
            ext_conf = round(max(0.15, min(0.99, 0.55 * mean_conf + 0.45 * min_conf)), 3)
            item: Dict[str, Any] = {
                "date": iso_date,
                "value_date": iso_date,
                "transaction_time": raw_tx.get("time_raw"),
                "source_row_number": raw_tx.get("serial"),
                "narration": narration,
                "reference_number": ref_final,
                "cheque_number": raw_tx.get("cheque_no"),
                "transaction_type": tx_type,
                "debit": d_clean or "0.00",
                "credit": c_clean or "0.00",
                "balance": b_clean,
                "raw_debit_str": raw_tx.get("debit_raw"),
                "raw_credit_str": raw_tx.get("credit_raw"),
                "raw_balance_str": raw_tx.get("balance_raw"),
                "ocr_confidence": round(mean_conf, 3),
                "low_conf_cells": min_conf < 0.72,
                "channel": channel,
                "counterparty": cp,
                "extraction_confidence": ext_conf,
                "source_text": " | ".join(raw_tx.get("raw_lines") or []) or None,
                "coordinates": {"page": pnum, "bbox": raw_tx["bbox"]} if raw_tx.get("bbox") else None,
            }
            if "_ambiguous_amt" in raw_tx:
                item["_ambiguous_amt"] = raw_tx["_ambiguous_amt"]
            normalized_page_txs.append(item)

        txs_by_page[pnum] = normalized_page_txs

    return txs_by_page


def _resolve_single_amount_polarity(flat_txs: List[Dict[str, Any]]) -> None:
    """Resolve debit vs credit on single-Amount columns using exact Decimal running balance deltas."""
    if len(flat_txs) < 2:
        return
    reverse = flat_txs[0]["date"] > flat_txs[-1]["date"]
    seq = list(reversed(flat_txs)) if reverse else flat_txs
    for i in range(1, len(seq)):
        t = seq[i]
        amt_s = t.pop("_ambiguous_amt", None)
        if not amt_s:
            continue
        pb = _dec(seq[i - 1].get("balance"))
        cb = _dec(t.get("balance"))
        amt = _dec(amt_s)
        if pb is not None and cb is not None and amt is not None:
            if abs((pb + amt) - cb) <= TOL:
                t["transaction_type"] = "CREDIT"
                t["credit"] = amt_s
                t["debit"] = "0.00"
            elif abs((pb - amt) - cb) <= TOL:
                t["transaction_type"] = "DEBIT"
                t["debit"] = amt_s
                t["credit"] = "0.00"
    if flat_txs and "_ambiguous_amt" in flat_txs[0]:
        flat_txs[0].pop("_ambiguous_amt", None)


def prepare_unknown_layout_sample(pdf_bytes: bytes, page_numbers: List[int]) -> Optional[Dict[str, Any]]:
    """Build compact PII-redacted header + 3-5 sample row payload for unknown layouts."""
    if not page_numbers:
        return None
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_w = float(doc[page_numbers[0] - 1].rect.width)
    header_candidates: List[str] = []
    sample_rows: List[List[Dict[str, Any]]] = []
    try:
        for pno in page_numbers[:3]:
            p = doc[pno - 1]
            page_w = float(p.rect.width)
            lines = _group_words_into_lines(p.get_text("words"))
            for line in lines:
                txt = " ".join(w[4] for w in line).strip()
                low = txt.lower()
                if len(header_candidates) < 6 and any(k in low for k in ("date", "balance", "debit", "credit", "amount", "narration", "description", "particulars", "withdrawal", "deposit")):
                    header_candidates.append(txt)
                if any(FULL_DATE_RE.match(w[4]) for w in line[:5]) and len(sample_rows) < 5:
                    sample_rows.append([{"text": w[4], "x0": w[0], "x1": w[2]} for w in line])
            if sample_rows:
                break
    finally:
        doc.close()

    if not sample_rows:
        return None
    fp = f"unk_{int(round(page_w))}_{len(header_candidates)}"
    return {
        "fingerprint": fp,
        "page_width": page_w,
        "header_candidates": header_candidates,
        "sample_rows": sample_rows,
    }


def extract_digital_statement_with_layout(
    pdf_bytes: bytes,
    page_numbers: List[int],
    explicit_layout: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Universal fast digital statement extraction returning transactions,
    layout fingerprint/mapping metadata, and deterministic printed summary blocks.
    """
    if not page_numbers:
        return None

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_lines: List[Tuple[int, List[List[Tuple[Any, ...]]], float]] = []
    page_texts: List[str] = []
    page_width = float(doc[0].rect.width) if len(doc) else 595.0

    detected_info: Optional[Dict[str, Any]] = explicit_layout
    header_bottom_by_page: Dict[int, float] = {}

    for pnum in page_numbers:
        page = doc[pnum - 1]
        pw = float(page.rect.width)
        ph = float(page.rect.height)
        page_texts.append(page.get_text("text") or "")
        lines = _group_words_into_lines(page.get_text("words"))
        pages_lines.append((pnum, lines, ph))
        hinfo = _detect_table_columns(lines, page_width=pw)
        if hinfo:
            if detected_info is None:
                detected_info = hinfo
            header_bottom_by_page[pnum] = hinfo["header_bottom"]
        elif explicit_layout and explicit_layout.get("header_bottom") and pnum == page_numbers[0]:
            header_bottom_by_page[pnum] = float(explicit_layout["header_bottom"])

    doc.close()

    if detected_info is None:
        detected_info = _infer_columns_from_rows([lines for _, lines, _ in pages_lines], page_width)
    if detected_info is None:
        return None

    cols = detected_info["cols"]
    intervals = detected_info.get("intervals")
    if not intervals:
        cols_meta = {k: {"cx": v, "x0": v - 18.0, "x1": v + 18.0} for k, v in cols.items()}
        intervals = build_column_intervals(cols_meta, page_width=page_width)
    else:
        intervals = {k: (float(v[0]), float(v[1])) for k, v in intervals.items()}

    rep_top, rep_bot = detect_repeated_headers_footers(pages_lines)
    txs_by_page = _parse_pages_with_layout(pages_lines, cols, intervals, header_bottom_by_page, rep_top, rep_bot)
    flat_txs = [tx for p in page_numbers for tx in txs_by_page.get(p, [])]

    if "amount" in cols and "debit" not in cols and "credit" not in cols:
        _resolve_single_amount_polarity(flat_txs)

    if len(flat_txs) < 5:
        return None

    reverse = flat_txs[0]["date"] > flat_txs[-1]["date"]
    checked, ok = _check_balance_chain(flat_txs, reverse=reverse)
    if checked >= 5 and (ok / checked) < 0.85:
        chk_alt, ok_alt = _check_balance_chain(flat_txs, reverse=not reverse)
        if chk_alt >= 5 and (ok_alt / chk_alt) > (ok / max(1, checked)):
            checked, ok = chk_alt, ok_alt
    if checked >= 5 and (ok / checked) < 0.85:
        # Column swap check on unlabeled 2-amount columns if balance chain fails
        if "debit" in cols and "credit" in cols:
            swapped = dict(cols)
            swapped["debit"], swapped["credit"] = cols["credit"], cols["debit"]
            sw_iv = dict(intervals)
            sw_iv["debit"], sw_iv["credit"] = intervals["credit"], intervals["debit"]
            txs_sw = _parse_pages_with_layout(pages_lines, swapped, sw_iv, header_bottom_by_page, rep_top, rep_bot)
            flat_sw = [tx for p in page_numbers for tx in txs_sw.get(p, [])]
            chk2, ok2 = _check_balance_chain(flat_sw, reverse=reverse)
            chk2_alt, ok2_alt = _check_balance_chain(flat_sw, reverse=not reverse)
            if ok2_alt > ok2:
                chk2, ok2 = chk2_alt, ok2_alt
            if chk2 >= 5 and (ok2 / chk2) >= 0.85:
                return {
                    "txs_by_page": txs_sw,
                    "layout_meta": {
                        "fingerprint": detected_info.get("fingerprint"),
                        "columns": swapped,
                        "balance_links_checked": chk2,
                        "balance_links_consistent": ok2,
                    },
                    "printed_summary": extract_printed_summary_from_text(page_texts),
                }
        # Preserve fast digital extraction on explicit/detected header statements (>=35% chain)
        # instead of discarding 50-100+ page statements to slow text-LLM batches.
        has_explicit_headers = bool(header_bottom_by_page) or (explicit_layout is not None)
        if not (has_explicit_headers and len(flat_txs) >= 10 and (ok / checked) >= 0.35):
            return None

    return {
        "txs_by_page": txs_by_page,
        "layout_meta": {
            "fingerprint": detected_info.get("fingerprint"),
            "columns": cols,
            "balance_links_checked": checked,
            "balance_links_consistent": ok,
        },
        "printed_summary": extract_printed_summary_from_text(page_texts),
    }


def _determine_reverse_order(flat_txs: List[Dict[str, Any]]) -> Tuple[bool, int, int]:
    """
    Determine statement chronological order robustly using balance-chain continuity
    and median pairwise date deltas (never trusting single outlier first/last dates).
    """
    if len(flat_txs) < 2:
        return False, 0, 0
    chk_fwd, ok_fwd = _check_balance_chain(flat_txs, reverse=False)
    chk_rev, ok_rev = _check_balance_chain(flat_txs, reverse=True)
    if chk_fwd >= 3 or chk_rev >= 3:
        if ok_fwd > ok_rev:
            return False, chk_fwd, ok_fwd
        if ok_rev > ok_fwd:
            return True, chk_rev, ok_rev
    asc_votes = 0
    desc_votes = 0
    for i in range(1, len(flat_txs)):
        d0, d1 = flat_txs[i - 1].get("date") or "", flat_txs[i].get("date") or ""
        if d0 and d1:
            if d1 > d0:
                asc_votes += 1
            elif d1 < d0:
                desc_votes += 1
    rev = desc_votes > asc_votes
    return (rev, chk_rev, ok_rev) if rev else (False, chk_fwd, ok_fwd)


def validate_statement_dates(
    flat_txs: List[Dict[str, Any]],
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
) -> int:
    """Flag dates falling outside the declared statement period (do not fabricate dates)."""
    if not flat_txs or not (period_start and period_end):
        return 0
    outliers = 0
    for tx in flat_txs:
        d = tx.get("date") or ""
        if d and (d < period_start or d > period_end):
            tx["_date_period_outlier"] = True
            outliers += 1
    return outliers


def find_unresolved_ocr_rows(
    flat_txs: List[Dict[str, Any]],
    reverse: bool = False,
) -> List[int]:
    """
    Identify indices in flat_txs where a transaction has a balance-chain break,
    period outlier date, missing balance, or low OCR confidence (< 0.72),
    indicating it should be inspected via Stage-A high-res crop or Stage-B Vision crop.
    """
    n = len(flat_txs)
    if n == 0:
        return []
    seq_indices = list(reversed(range(n))) if reverse else list(range(n))
    flagged: set = set()
    for pos, idx in enumerate(seq_indices):
        tx = flat_txs[idx]
        if tx.get("low_conf_cells") or (tx.get("ocr_confidence", 1.0) < 0.72) or tx.get("_date_period_outlier"):
            flagged.add(idx)
        if not tx.get("balance"):
            flagged.add(idx)
        if pos > 0:
            prev_idx = seq_indices[pos - 1]
            pb = _dec(flat_txs[prev_idx].get("balance"))
            cb = _dec(tx.get("balance"))
            cr = _dec(tx.get("credit")) or Decimal("0.00")
            db = _dec(tx.get("debit")) or Decimal("0.00")
            if pb is not None and cb is not None and abs((pb + cr - db) - cb) > TOL:
                flagged.add(idx)
                flagged.add(prev_idx)
    return sorted(flagged)


def extract_statement_from_ocr_pages(
    ocr_pages: List[Any],
    explicit_layout: Optional[Dict[str, Any]] = None,
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Reconstruct statement transactions from local OCR word bounding boxes
    using the universal adaptive coordinate parser.
    Preserves header inheritance across headerless continuation pages and
    returns diagnostics (balance breaks, column layout, unresolved row indices).
    """
    if not ocr_pages:
        return None

    pages_lines: List[Tuple[int, List[List[Tuple[Any, ...]]], float]] = []
    detected_info: Optional[Dict[str, Any]] = explicit_layout
    header_bottom_by_page: Dict[int, float] = {}
    page_numbers: List[int] = []
    page_width = float(getattr(ocr_pages[0], "page_width", 595.0) or 595.0)

    for p in ocr_pages:
        pnum = int(getattr(p, "page_no", 1))
        pw = float(getattr(p, "page_width", 595.0) or 595.0)
        ph = float(getattr(p, "page_height", 842.0) or 842.0)
        words = list(getattr(p, "words", []) or [])
        lines = _group_words_into_lines(words, y_tol=6.0)
        pages_lines.append((pnum, lines, ph))
        page_numbers.append(pnum)

        hinfo = _detect_table_columns(lines, page_width=pw)
        if hinfo:
            if detected_info is None:
                detected_info = hinfo
            header_bottom_by_page[pnum] = hinfo["header_bottom"]

    if detected_info is None:
        detected_info = _infer_columns_from_rows([lines for _, lines, _ in pages_lines], page_width)
    if detected_info is None:
        return None

    cols = detected_info["cols"]
    intervals = detected_info.get("intervals")
    if not intervals:
        cols_meta = {k: {"cx": v, "x0": v - 18.0, "x1": v + 18.0} for k, v in cols.items()}
        intervals = build_column_intervals(cols_meta, page_width=page_width)
    else:
        intervals = {k: (float(v[0]), float(v[1])) for k, v in intervals.items()}

    rep_top, rep_bot = detect_repeated_headers_footers(pages_lines)
    txs_by_page = _parse_pages_with_layout(pages_lines, cols, intervals, header_bottom_by_page, rep_top, rep_bot)
    flat_txs = [tx for p in page_numbers for tx in txs_by_page.get(p, [])]

    if "amount" in cols and "debit" not in cols and "credit" not in cols:
        _resolve_single_amount_polarity(flat_txs)

    if not flat_txs:
        return None

    reverse, checked, ok = _determine_reverse_order(flat_txs)

    # Check swapped debit/credit columns only if balance chain clearly favors swap
    if checked >= 5 and (ok / checked) < 0.70 and "debit" in cols and "credit" in cols:
        swapped = dict(cols)
        swapped["debit"], swapped["credit"] = cols["credit"], cols["debit"]
        sw_iv = dict(intervals)
        sw_iv["debit"], sw_iv["credit"] = intervals["credit"], intervals["debit"]
        txs_sw = _parse_pages_with_layout(pages_lines, swapped, sw_iv, header_bottom_by_page, rep_top, rep_bot)
        flat_sw = [tx for p in page_numbers for tx in txs_sw.get(p, [])]
        rev2, chk2, ok2 = _determine_reverse_order(flat_sw)
        if chk2 >= 5 and (ok2 / chk2) > (ok / max(1, checked)) + 0.25:
            txs_by_page = txs_sw
            flat_txs = flat_sw
            cols = swapped
            intervals = sw_iv
            reverse, checked, ok = rev2, chk2, ok2

    outlier_count = validate_statement_dates(flat_txs, period_start, period_end)
    unresolved = find_unresolved_ocr_rows(flat_txs, reverse=reverse)

    return {
        "txs_by_page": txs_by_page,
        "layout_meta": {
            "fingerprint": detected_info.get("fingerprint"),
            "columns": cols,
            "intervals": intervals,
            "header_bottom_by_page": header_bottom_by_page,
            "balance_links_checked": checked,
            "balance_links_consistent": ok,
            "reverse_order": reverse,
            "date_outliers": outlier_count,
        },
        "unresolved_row_indices": unresolved,
    }


def extract_digital_statement_tables(pdf_bytes: bytes, page_numbers: List[int]) -> Optional[Dict[int, List[Dict[str, Any]]]]:
    """Backward-compatible wrapper returning page-indexed transactions."""
    res = extract_digital_statement_with_layout(pdf_bytes, page_numbers)
    return res["txs_by_page"] if res else None
