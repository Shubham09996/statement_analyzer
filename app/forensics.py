"""
PDF Structural & Metadata Forensics Engine.

Analyzes raw PDF bytes, cross-reference/EOF structure, metadata/XMP,
digital signatures, embedded fonts, overlapping/whiteout drawings,
annotations, and hidden/duplicate text layers to detect whether a PDF
has been edited or tampered with.
"""

from __future__ import annotations

import hashlib
import io
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF
from pypdf import PdfReader


# Known PDF editing / manipulation software (high/medium suspicion on bank statements)
HIGH_RISK_EDITORS = [
    "photoshop",
    "illustrator",
    "gimp",
    "canva",
    "inkscape",
    "coreldraw",
    "paint",
    "affinity",
    "ilovepdf",
    "smallpdf",
    "sejda",
    "pdfescape",
    "dochub",
    "sodapdf",
    "pdf2go",
    "lightpdf",
    "hi-pdf",
    "hipdf",
    "xodo",
    "kami",
]

MEDIUM_RISK_EDITORS = [
    "foxit",
    "nitro",
    "pdf-xchange",
    "phantompdf",
    "libreoffice",
    "openoffice",
    "wps",
    "microsoft word",
    "word ",
    "preview",
    "mac os x",
    "quartz pdfcontext",
    "acrobat",
    "pdfsam",
    "qpdf",
    "pdftk",
]

TRUSTED_BANK_GENERATORS = [
    "jasperreports",
    "crystal reports",
    "oracle",
    "finacle",
    "itext",
    "apache fop",
    "pdfbox",
    "reportlab",
    "fpdf",
    "tcpdf",
    "wkhtmltopdf",
    "birt",
    "sap ",
    "pega",
    "pitney bowes",
    "skia/pdf",
    "headlesschrome",
    "chromium",
    "puppeteer",
    "playwright",
    "pdfium",
]


def _parse_pdf_date(date_str: Optional[str]) -> Optional[datetime]:
    """Parse PDF date format D:YYYYMMDDHHmmSS+HH'mm' into naive/offset datetime."""
    if not date_str or not isinstance(date_str, str):
        return None
    cleaned = date_str.strip()
    if cleaned.startswith("D:"):
        cleaned = cleaned[2:]
    match = re.match(r"^(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?", cleaned)
    if not match:
        return None
    parts = [int(g) if g else 1 for g in match.groups()[:3]]
    time_parts = [int(g) if g else 0 for g in match.groups()[3:]]
    try:
        return datetime(parts[0], parts[1], parts[2], time_parts[0], time_parts[1], time_parts[2])
    except ValueError:
        return None


def _extract_xmp_software(raw_bytes: bytes) -> Dict[str, str]:
    """Extract CreatorTool / Producer / ModifyDate from embedded XMP XML if present."""
    result: Dict[str, str] = {}
    try:
        # Avoid decoding multi-MB binary image streams; inspect XMP packet or head/tail slices only
        x_start = raw_bytes.find(b"<x:xmpmeta")
        if x_start != -1:
            x_end = raw_bytes.find(b"</x:xmpmeta>", x_start)
            xmp_bytes = raw_bytes[x_start : (x_end + 12 if x_end != -1 else x_start + 32768)]
        elif len(raw_bytes) > 131072:
            xmp_bytes = raw_bytes[:65536] + b"\n" + raw_bytes[-65536:]
        else:
            xmp_bytes = raw_bytes
        text = xmp_bytes.decode("latin-1", errors="ignore")
        for tag, key in [
            ("xmp:CreatorTool", "xmp_creator_tool"),
            ("pdf:Producer", "xmp_producer"),
            ("xmp:CreateDate", "xmp_create_date"),
            ("xmp:ModifyDate", "xmp_modify_date"),
            ("xmp:MetadataDate", "xmp_metadata_date"),
        ]:
            m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
            if m:
                result[key] = m.group(1).strip()
            else:
                m_attr = re.search(rf'{tag}\s*=\s*"([^"]+)"', text, re.IGNORECASE)
                if m_attr:
                    result[key] = m_attr.group(1).strip()
    except Exception:
        pass
    return result


class PdfPasswordRequiredError(Exception):
    """Raised when a PDF is encrypted and no password was supplied."""


class PdfInvalidPasswordError(Exception):
    """Raised when the supplied PDF password fails authentication."""


def unlock_pdf_bytes(pdf_bytes: bytes, password: Optional[str] = None) -> bytes:
    """
    If pdf_bytes is encrypted, authenticate with `password` and return unlocked
    PDF bytes in memory. Leaves unencrypted PDFs untouched.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if not doc.is_encrypted:
            return pdf_bytes
        if not password:
            raise PdfPasswordRequiredError("This PDF is password-protected. Please enter the PDF password.")
        if doc.authenticate(password) == 0:
            raise PdfInvalidPasswordError("Incorrect PDF password. Please check and try again.")
        return doc.tobytes()
    finally:
        doc.close()


def analyze_pdf_forensics(pdf_bytes: bytes, password: Optional[str] = None) -> Dict[str, Any]:
    """
    Perform comprehensive PDF metadata, structural, font, drawing, and
    annotation forensics on raw PDF bytes.
    """
    sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    findings: List[Dict[str, Any]] = []
    score = 0

    def add_finding(
        code: str,
        severity: str,
        category: str,
        title: str,
        description: str,
        points: int = 0,
        page: Optional[int] = None,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> None:
        nonlocal score
        score += points
        findings.append(
            {
                "code": code,
                "severity": severity,
                "category": category,
                "title": title,
                "description": description,
                "points": points,
                "page": page,
                "evidence": evidence or {},
            }
        )

    # 1. Raw byte checks (incremental updates, EOF count, JS, signatures)
    eof_count = len(re.findall(rb"%%EOF", pdf_bytes))
    startxref_count = len(re.findall(rb"startxref", pdf_bytes))
    has_signature_dict = bool(re.search(rb"/Type\s*/Sig\b|/ByteRange\s*\[", pdf_bytes))
    has_js = bool(re.search(rb"/JavaScript\b|/JS\b", pdf_bytes))
    has_redact_marker = bool(re.search(rb"/Redact\b", pdf_bytes))

    if eof_count > 1:
        pts = 20 if eof_count >= 3 else 12
        add_finding(
            code="INCREMENTAL_UPDATES",
            severity="MEDIUM" if eof_count == 2 else "HIGH",
            category="STRUCTURE",
            title="Multiple PDF incremental updates detected",
            description=(
                f"Found {eof_count} %%EOF markers ({startxref_count} startxref blocks). "
                "Incremental saves indicate the PDF was re-opened and modified after initial generation."
            ),
            points=pts,
            evidence={"eof_count": eof_count, "startxref_count": startxref_count},
        )

    if has_js:
        add_finding(
            code="EMBEDDED_JAVASCRIPT",
            severity="MEDIUM",
            category="STRUCTURE",
            title="Embedded JavaScript detected in PDF",
            description="PDF contains /JavaScript or /JS action objects, which are uncommon in static bank statements.",
            points=10,
        )

    if has_redact_marker:
        add_finding(
            code="REDACTION_OBJECTS",
            severity="HIGH",
            category="STRUCTURE",
            title="Redaction annotations or objects found",
            description="PDF contains redaction markers indicating content was intentionally masked or removed.",
            points=25,
        )

    # 2. Metadata & XMP checks
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    was_encrypted = doc.is_encrypted
    if was_encrypted:
        if not password:
            doc.close()
            raise PdfPasswordRequiredError("This PDF is password-protected. Please enter the PDF password.")
        if doc.authenticate(password) == 0:
            doc.close()
            raise PdfInvalidPasswordError("Incorrect PDF password. Please check and try again.")
    page_count = len(doc)
    fitz_meta = doc.metadata or {}

    pypdf_meta: Dict[str, str] = {}
    if not fitz_meta.get("creator") and not fitz_meta.get("producer") and len(pdf_bytes) <= 8 * 1024 * 1024:
        try:
            reader = PdfReader(io.BytesIO(pdf_bytes))
            if reader.metadata:
                for k, v in reader.metadata.items():
                    pypdf_meta[str(k).lstrip("/")] = str(v)
        except Exception:
            pass

    xmp_info = _extract_xmp_software(pdf_bytes)

    creator = (fitz_meta.get("creator") or pypdf_meta.get("Creator") or "").strip()
    producer = (fitz_meta.get("producer") or pypdf_meta.get("Producer") or "").strip()
    creation_date_raw = (fitz_meta.get("creationDate") or pypdf_meta.get("CreationDate") or "").strip()
    mod_date_raw = (fitz_meta.get("modDate") or pypdf_meta.get("ModDate") or "").strip()
    author = (fitz_meta.get("author") or pypdf_meta.get("Author") or "").strip()

    software_combined = " | ".join(
        filter(
            None,
            [
                creator,
                producer,
                xmp_info.get("xmp_creator_tool", ""),
                xmp_info.get("xmp_producer", ""),
            ],
        )
    )
    software_lower = software_combined.lower()

    matched_high = [kw for kw in HIGH_RISK_EDITORS if kw in software_lower]
    matched_med = [kw for kw in MEDIUM_RISK_EDITORS if kw in software_lower]
    matched_trusted = [kw for kw in TRUSTED_BANK_GENERATORS if kw in software_lower]

    if matched_high:
        add_finding(
            code="HIGH_RISK_EDITOR_SOFTWARE",
            severity="HIGH",
            category="METADATA",
            title="PDF created or edited with image/PDF manipulation software",
            description=(
                f"Metadata references editing software ({', '.join(matched_high)}): '{software_combined}'. "
                "Authentic bank statements are normally generated by core banking or server-side reporting engines."
            ),
            points=35,
            evidence={"matched": matched_high, "creator": creator, "producer": producer, "xmp": xmp_info},
        )
    elif matched_med and not matched_trusted:
        add_finding(
            code="DESKTOP_PDF_EDITOR_SOFTWARE",
            severity="MEDIUM",
            category="METADATA",
            title="PDF touched by desktop/office PDF editor",
            description=(
                f"Metadata references desktop/office PDF software ({', '.join(matched_med)}): '{software_combined}'. "
                "This can happen if a statement was printed-to-PDF or edited in a PDF/document editor."
            ),
            points=18,
            evidence={"matched": matched_med, "creator": creator, "producer": producer, "xmp": xmp_info},
        )
    elif not software_combined:
        add_finding(
            code="STRIPPED_METADATA",
            severity="INFO",
            category="METADATA",
            title="PDF Creator and Producer metadata missing or stripped",
            description="Both Creator and Producer metadata fields are empty.",
            points=4,
        )

    c_dt = _parse_pdf_date(creation_date_raw)
    m_dt = _parse_pdf_date(mod_date_raw)
    if c_dt and m_dt:
        diff_seconds = abs((m_dt - c_dt).total_seconds())
        if diff_seconds > 600:
            pts = 20 if diff_seconds > 86400 else 12
            add_finding(
                code="MODIFICATION_DATE_MISMATCH",
                severity="HIGH" if diff_seconds > 86400 else "MEDIUM",
                category="METADATA",
                title="Modification date differs from creation date",
                description=(
                    f"CreationDate ({creation_date_raw}) and ModDate ({mod_date_raw}) differ by "
                    f"{int(diff_seconds)} seconds, indicating post-creation modification."
                ),
                points=pts,
                evidence={
                    "creation_date": creation_date_raw,
                    "mod_date": mod_date_raw,
                    "diff_seconds": int(diff_seconds),
                },
            )

    # 3. Page-level structural checks: fonts, whiteout rects, overlapping text, annotations, image patches
    all_page_font_sets: List[set] = []
    numeric_font_counter: Counter = Counter()
    numeric_font_pages: Dict[str, List[int]] = defaultdict(list)
    whiteout_hits: List[Dict[str, Any]] = []
    total_raw_whiteout_hits = 0
    any_page_systemic_white = False
    overlap_text_hits: List[Dict[str, Any]] = []
    annotation_hits: List[Dict[str, Any]] = []
    image_only_pages: List[int] = []
    text_pages: List[int] = []
    patch_image_pages: List[Dict[str, Any]] = []

    for page_idx in range(page_count):
        page = doc[page_idx]
        pnum = page_idx + 1

        # Annotations check
        annots = list(page.annots() or [])
        for annot in annots:
            atype = annot.type[1] if annot.type else "Unknown"
            if atype.lower() not in ("link",):
                annotation_hits.append({"page": pnum, "type": atype, "rect": list(annot.rect)})

        # Extract text dictionary & collect spans
        text_dict = page.get_text("dict")
        page_fonts = set()
        spans: List[Dict[str, Any]] = []

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    txt = (span.get("text") or "").strip()
                    if not txt:
                        continue
                    font_name = span.get("font", "unknown")
                    # Strip random subset prefix like ABCDEF+FontName for family comparison,
                    # but keep full font name to detect re-embedded subsets!
                    base_font = font_name.split("+")[-1] if "+" in font_name else font_name
                    size = round(float(span.get("size", 0)), 1)
                    bbox = span["bbox"]  # (x0, y0, x1, y1) tuple — fast intersection
                    page_fonts.add(font_name)
                    spans.append(
                        {
                            "text": txt,
                            "font": font_name,
                            "base_font": base_font,
                            "size": size,
                            "bbox": bbox,
                        }
                    )
                    # Track numeric/currency-looking amounts inside spans (amounts/balances)
                    num_matches = re.findall(r"[\-\+]?\d[\d,]*\.\d{2}", txt)
                    if num_matches:
                        key = f"{font_name}@{size}"
                        numeric_font_counter[key] += len(num_matches)
                        if len(numeric_font_pages[key]) < 5:
                            numeric_font_pages[key].append(pnum)

        all_page_font_sets.append(page_fonts)
        images = page.get_images(full=False)
        if spans:
            text_pages.append(pnum)
        elif images:
            image_only_pages.append(pnum)

        # Check for raster image patches inside text-bearing pages
        if spans and len(images) >= 4:
            small_patches = 0
            page_area = page.rect.width * page.rect.height
            for img in images:
                xref = img[0]
                for r in page.get_image_rects(xref):
                    r_area = r.width * r.height
                    if 0.002 * page_area < r_area < 0.25 * page_area:
                        small_patches += 1
            if small_patches >= 3:
                patch_image_pages.append({"page": pnum, "patch_count": small_patches})

        # Check for white/opaque rectangles overlapping text spans (whiteout tampering)
        # Skip drawing extraction on image-only pages with no text spans
        if spans:
            drawings = page.get_cdrawings()
            opaque_rects: List[Tuple[float, float, float, float]] = []
            max_w = page.rect.width * 0.85
            for d in drawings:
                fill = d.get("fill")
                if fill and len(fill) == 3 and fill[0] > 0.96 and fill[1] > 0.96 and fill[2] > 0.96:
                    r = d.get("rect")
                    if r:
                        rw = r[2] - r[0]
                        rh = r[3] - r[1]
                        if 8 < rw < max_w and 6 < rh < 60:
                            opaque_rects.append((r[0], r[1], r[2], r[3]))

            if opaque_rects:
                page_hits: List[Dict[str, Any]] = []
                for ox0, oy0, ox1, oy1 in opaque_rects:
                    for sp in spans:
                        sx0, sy0, sx1, sy1 = sp["bbox"]
                        if ox1 <= sx0 or ox0 >= sx1 or oy1 <= sy0 or oy0 >= sy1:
                            continue
                        iw = min(ox1, sx1) - max(ox0, sx0)
                        ih = min(oy1, sy1) - max(oy0, sy0)
                        s_area = max(1.0, (sx1 - sx0) * (sy1 - sy0))
                        if (iw * ih) / s_area > 0.45 and len(sp["text"]) >= 2:
                            page_hits.append(
                                {
                                    "page": pnum,
                                    "text": sp["text"][:40],
                                    "rect": [round(ox0, 1), round(oy0, 1), round(ox1, 1), round(oy1, 1)],
                                }
                            )
                            break
                    if len(page_hits) > 8:
                        break
                total_raw_whiteout_hits += len(page_hits)
                if len(page_hits) > 8:
                    any_page_systemic_white = True
                elif 1 <= len(page_hits) <= 8:
                    whiteout_hits.extend(page_hits)

        # Check for overlapping/duplicate text spans at nearly identical coordinates
        n_spans = len(spans)
        for i in range(n_spans):
            x0, y0, x1, y1 = spans[i]["bbox"]
            a1 = max(1.0, (x1 - x0) * (y1 - y0))
            txt_i = spans[i]["text"]
            for j in range(i + 1, min(i + 25, n_spans)):
                bx0, by0, bx1, by1 = spans[j]["bbox"]
                if x1 <= bx0 or x0 >= bx1 or y1 <= by0 or y0 >= by1:
                    continue
                ia = (min(x1, bx1) - max(x0, bx0)) * (min(y1, by1) - max(y0, by0))
                if ia / a1 > 0.85 and txt_i != spans[j]["text"]:
                    overlap_text_hits.append(
                        {
                            "page": pnum,
                            "text_1": txt_i[:30],
                            "text_2": spans[j]["text"][:30],
                        }
                    )

    if annotation_hits:
        add_finding(
            code="EDIT_ANNOTATIONS_PRESENT",
            severity="HIGH",
            category="STRUCTURE",
            title="Overlay annotations detected on PDF pages",
            description=(
                f"Found {len(annotation_hits)} non-link annotation(s) (e.g., FreeText, Stamp, Square) "
                "which are commonly used to type over or mask statement values."
            ),
            points=25,
            page=annotation_hits[0]["page"],
            evidence={"annotations": annotation_hits[:10]},
        )

    if not any_page_systemic_white and total_raw_whiteout_hits <= 12 and (
        2 <= len(whiteout_hits) <= 12
        or (len(whiteout_hits) == 1 and re.search(r"\d+\.\d{2}", whiteout_hits[0]["text"]))
    ):
        add_finding(
            code="WHITEOUT_OVERLAY_RECTS",
            severity="HIGH",
            category="STRUCTURE",
            title="Opaque white rectangles overlapping text",
            description=(
                f"Detected {len(whiteout_hits)} instance(s) of light/white filled rectangles overlapping "
                "text spans, a common signature of whiteout-and-retype PDF editing."
            ),
            points=25,
            page=whiteout_hits[0]["page"],
            evidence={"samples": whiteout_hits[:8]},
        )

    if len(overlap_text_hits) >= 2:
        add_finding(
            code="OVERLAPPING_TEXT_SPANS",
            severity="HIGH",
            category="STRUCTURE",
            title="Overlapping different text spans at same coordinates",
            description=(
                f"Detected {len(overlap_text_hits)} location(s) where different text objects occupy the same "
                "bounding box, indicating layered text edits."
            ),
            points=25,
            page=overlap_text_hits[0]["page"],
            evidence={"samples": overlap_text_hits[:8]},
        )

    if patch_image_pages:
        add_finding(
            code="RASTER_PATCH_IMAGES",
            severity="MEDIUM",
            category="STRUCTURE",
            title="Multiple raster image patches on text pages",
            description=(
                f"Found {len(patch_image_pages)} text-bearing page(s) containing multiple small raster image patches."
            ),
            points=15,
            page=patch_image_pages[0]["page"],
            evidence={"pages": patch_image_pages[:5]},
        )

    # Font consistency check across numeric amount/balance spans
    if len(numeric_font_counter) >= 2:
        total_num_spans = sum(numeric_font_counter.values())
        dominant_font, dominant_count = numeric_font_counter.most_common(1)[0]
        outlier_fonts = [
            {"font": k, "count": v, "pages": numeric_font_pages[k]}
            for k, v in numeric_font_counter.items()
            if k != dominant_font and (
                (v <= 4 and (v / max(1, total_num_spans)) < 0.05)
                or (total_num_spans < 60 and v <= 2)
            )
        ]
        if outlier_fonts and total_num_spans >= 10:
            def _norm_family(fname: str) -> str:
                f = fname.split("+")[-1].split("@")[0].lower()
                f = re.sub(r"[-_,]?(bold|regular|italic|oblique|medium|semibold|light|black|thin|roman|mt|psmt)+", "", f)
                f = f.strip("-_, ")
                if f in ("helvetica", "arial", "liberationsans", "nimbussans", "nimbussansl"):
                    return "sans_std"
                if f in ("times", "timesnewroman", "liberationserif", "nimbusroman"):
                    return "serif_std"
                return f

            dom_base = _norm_family(dominant_font)
            strong_outliers = [
                o for o in outlier_fonts if _norm_family(o["font"]) != dom_base
            ]
            if strong_outliers:
                add_finding(
                    code="NUMERIC_FONT_INCONSISTENCY",
                    severity="HIGH",
                    category="FONTS",
                    title="Inconsistent font family in numeric amounts/balances",
                    description=(
                        f"Dominant numeric font is '{dominant_font}' ({dominant_count}/{total_num_spans} amounts), "
                        f"but {len(strong_outliers)} outlier font(s) appear on select amounts: "
                        + ", ".join(f"{o['font']} (x{o['count']})" for o in strong_outliers[:4])
                    ),
                    points=25,
                    page=strong_outliers[0]["pages"][0] if strong_outliers[0]["pages"] else None,
                    evidence={"dominant": dominant_font, "outliers": strong_outliers[:6]},
                )

    non_trailing_img_pages = [p for p in image_only_pages if not (page_count >= 3 and p == page_count)]
    if non_trailing_img_pages and text_pages:
        add_finding(
            code="MIXED_TEXT_AND_IMAGE_PAGES",
            severity="MEDIUM",
            category="STRUCTURE",
            title="Mixed native-text and rasterized image pages",
            description=(
                f"Pages {non_trailing_img_pages[:10]} are image-only while other pages have selectable text. "
                "Replacing or editing individual pages via image editors often produces mixed page types."
            ),
            points=18,
            page=non_trailing_img_pages[0],
            evidence={"image_only_pages": non_trailing_img_pages, "text_pages_count": len(text_pages)},
        )

    doc.close()

    capped_score = min(100, score)
    if capped_score >= 45:
        verdict = "LIKELY_EDITED"
    elif capped_score >= 18:
        verdict = "SUSPICIOUS"
    else:
        verdict = "AUTHENTIC"

    return {
        "source_sha256": sha256,
        "page_count": page_count,
        "verdict": verdict,
        "risk_score": capped_score,
        "has_digital_signature": has_signature_dict,
        "eof_count": eof_count,
        "metadata": {
            "creator": creator or None,
            "producer": producer or None,
            "author": author or None,
            "creation_date": creation_date_raw or None,
            "mod_date": mod_date_raw or None,
            "xmp": xmp_info,
        },
        "page_composition": {
            "text_pages": len(text_pages),
            "image_only_pages": len(image_only_pages),
            "numeric_font_distribution": dict(numeric_font_counter.most_common(10)),
        },
        "findings": findings,
    }
