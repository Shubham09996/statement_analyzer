"""
Local OCR-First & OpenCV Preprocessing Engine (StatementLens AI).

Runs PaddleOCR-compatible PP-OCRv4 (via RapidOCR ONNX Runtime or native PaddleOCR
when available, with optional Tesseract fallback) over embedded scanned images or
adaptively rendered PDF pages. Outputs normalized word-level PDF-point bounding boxes
with per-token confidence scores, image hashing cache, Stage-A high-zoom crop retries,
and geometric summary/header extraction.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import fitz
import numpy as np

from app.table_parser import _clean_amount, _normalize_date

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
PREPROC_VERSION = "v2"

_ENGINE_LOCK = threading.Lock()
_RAPID_OCR_INSTANCE: Any = None
_PADDLE_OCR_INSTANCE: Any = None
_TESSERACT_CMD: Optional[str] = None
_TESSERACT_CHECKED = False


def _find_tesseract_cmd() -> Optional[str]:
    global _TESSERACT_CMD, _TESSERACT_CHECKED
    if _TESSERACT_CHECKED:
        return _TESSERACT_CMD
    _TESSERACT_CHECKED = True
    cmd = shutil.which("tesseract")
    if not cmd:
        for cand in (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            "/usr/bin/tesseract",
            "/usr/local/bin/tesseract",
        ):
            if os.path.exists(cand):
                cmd = cand
                break
    _TESSERACT_CMD = cmd
    return _TESSERACT_CMD


def get_ocr_engine_info() -> Dict[str, Any]:
    """Return available local OCR engines for health and diagnostics."""
    has_rapid = False
    has_paddle = False
    try:
        import rapidocr_onnxruntime  # noqa: F401
        has_rapid = True
    except Exception:
        pass
    try:
        import paddleocr  # noqa: F401
        has_paddle = True
    except Exception:
        pass
    tess_cmd = _find_tesseract_cmd()
    has_tess = False
    if tess_cmd:
        try:
            import pytesseract  # noqa: F401
            has_tess = True
        except Exception:
            pass
    primary = "rapidocr_ppocr_v4" if has_rapid else ("paddleocr" if has_paddle else ("pytesseract" if has_tess else "none"))
    return {
        "primary_engine": primary,
        "rapidocr_available": has_rapid,
        "paddleocr_available": has_paddle,
        "tesseract_available": has_tess,
        "opencv_version": getattr(cv2, "__version__", "unknown"),
    }


def _get_rapid_ocr():
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is not None:
        return _RAPID_OCR_INSTANCE
    with _ENGINE_LOCK:
        if _RAPID_OCR_INSTANCE is None:
            from rapidocr_onnxruntime import RapidOCR
            _RAPID_OCR_INSTANCE = RapidOCR(use_angle_cls=False)
    return _RAPID_OCR_INSTANCE


def _get_paddle_ocr():
    global _PADDLE_OCR_INSTANCE
    if _PADDLE_OCR_INSTANCE is not None:
        return _PADDLE_OCR_INSTANCE
    with _ENGINE_LOCK:
        if _PADDLE_OCR_INSTANCE is None:
            from paddleocr import PaddleOCR
            _PADDLE_OCR_INSTANCE = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    return _PADDLE_OCR_INSTANCE


@dataclass
class PageOCRResult:
    page_no: int
    page_width: float
    page_height: float
    words: List[Tuple[float, float, float, float, str, float]]  # (x0, y0, x1, y1, text, conf)
    mean_confidence: float
    low_conf_count: int
    engine: str
    preprocessing: str
    zoom: float
    image_sha256: str
    source_kind: str
    img_width: int
    img_height: int
    skew_angle_deg: float = 0.0

    def to_cache_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_cache_dict(cls, data: Dict[str, Any]) -> "PageOCRResult":
        words = [tuple(w) for w in data.get("words", [])]
        data = dict(data)
        data["words"] = words
        return cls(**data)


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """
    Estimate dominant near-horizontal text skew in degrees.
    Returns 0.0 for crisp upright renders or ambiguous angles.
    """
    try:
        h, w = gray.shape[:2]
        if h < 100 or w < 100:
            return 0.0
        # Downsample large images (~3x) for 9x faster skew estimation
        if h > 700 or w > 700:
            gray = gray[::3, ::3]
            h, w = gray.shape[:2]
        # Invert binary so dark ink becomes foreground
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Connect words horizontally into text lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 45), 2))
        connected = cv2.dilate(bw, kernel, iterations=1)
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        angles: List[float] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 180:
                continue
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            ang = rect[2]
            if rw < rh:
                rw, rh = rh, rw
                ang += 90.0
            if rw < max(40.0, rh * 2.5):
                continue
            if ang > 45.0:
                ang -= 90.0
            elif ang < -45.0:
                ang += 90.0
            if abs(ang) <= 12.0:
                angles.append(float(ang))
        if len(angles) < 5:
            return 0.0
        med = float(np.median(angles))
        if abs(med) < 0.45:
            return 0.0
        return round(med, 2)
    except Exception:
        return 0.0


def _deskew_bgr(img_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        img_bgr,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_bgr_image(img_bgr: np.ndarray, mode: str = "raw") -> Tuple[np.ndarray, float]:
    """
    Apply OpenCV preprocessing modes:
      - 'raw': untouched image (best for crisp vector/digital-print PDFs)
      - 'deskew': deskew only if meaningful tilt (0.45..12 deg)
      - 'clahe_denoise': contrast enhancement + light denoising + sharpening (+ deskew)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    skew = _estimate_skew_angle(gray)
    out = img_bgr
    if abs(skew) >= 0.45 and mode in ("deskew", "clahe_denoise"):
        out = _deskew_bgr(out, skew)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    if mode == "clahe_denoise":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.bilateralFilter(enhanced, d=5, sigmaColor=28, sigmaSpace=28)
        blur = cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.0)
        sharp = cv2.addWeighted(denoised, 1.35, blur, -0.35, 0)
        out = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
    return out, skew


def _extract_page_image_bgr(
    doc: fitz.Document,
    page: fitz.Page,
    zoom: float = 2.5,
) -> Tuple[np.ndarray, str, str]:
    """
    Extract embedded full-page scan image if one covers >= 65% of page area at
    usable resolution, avoiding redundant resampling; otherwise render page via PyMuPDF.
    Returns (img_bgr, image_sha256, source_kind).
    """
    page_w = float(page.rect.width or 595.0)
    page_h = float(page.rect.height or 842.0)
    page_area = max(1.0, page_w * page_h)

    try:
        imgs = page.get_images(full=True)
        if imgs:
            best_xref = None
            best_coverage = 0.0
            for img_info in imgs:
                xref = img_info[0]
                rects = page.get_image_rects(xref)
                for r in rects:
                    cov = abs(float(r.width) * float(r.height)) / page_area
                    if cov > best_coverage:
                        best_coverage = cov
                        best_xref = xref
            if best_xref is not None and best_coverage >= 0.65:
                extracted = doc.extract_image(best_xref)
                if extracted and extracted.get("image"):
                    raw_bytes = extracted["image"]
                    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if decoded is not None and decoded.shape[1] >= 900 and decoded.shape[0] >= 1100:
                        sha = hashlib.sha256(raw_bytes).hexdigest()
                        ih, iw = decoded.shape[:2]
                        if iw > 1550 or ih > 2150:
                            scale = min(1550.0 / iw, 2150.0 / ih)
                            decoded = cv2.resize(decoded, (max(1, int(iw * scale)), max(1, int(ih * scale))), interpolation=cv2.INTER_AREA)
                        return decoded, sha, "embedded_image"
    except Exception:
        pass

    # Clamp effective zoom on oversized page dimensions (> 1650px wide) to avoid slowness on huge canvases
    eff_zoom = zoom
    if page_w * zoom > 1650.0:
        eff_zoom = max(1.8, 1650.0 / max(1.0, page_w))
    pix = page.get_pixmap(matrix=fitz.Matrix(eff_zoom, eff_zoom), alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n >= 3:
        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    else:
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    sha = hashlib.sha256(bgr.tobytes()).hexdigest()
    return bgr, sha, "rendered_pixmap"


def _split_ocr_box_into_words(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    text: str,
    conf: float,
) -> List[Tuple[float, float, float, float, str, float]]:
    """
    Convert a line/cell OCR detection box into word-level tokens with proportional
    X-coordinates so merged horizontal detections do not collapse table columns.
    """
    clean = str(text or "").strip()
    if not clean:
        return []
    n_chars = len(clean)
    if n_chars <= 1 or " " not in clean:
        return [(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2), clean, round(conf, 4))]

    width = max(1.0, x1 - x0)
    words: List[Tuple[float, float, float, float, str, float]] = []
    # Split only on whitespace runs; keep internal narration together unless separated by >= 2 spaces
    # OR when clearly containing tabular numeric/date boundaries
    has_wide_gap = bool(re.search(r"\s{2,}", clean))
    tokens = list(re.finditer(r"\S+", clean))
    if len(tokens) == 1:
        return [(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2), clean, round(conf, 4))]

    # Split into word tokens whenever there is whitespace so column interval mapping works cleanly;
    # line reconstruction in table_parser re-joins words belonging to the same narration column.
    for m in tokens:
        tok = m.group(0)
        wx0 = x0 + (m.start() / n_chars) * width
        wx1 = x0 + (m.end() / n_chars) * width
        words.append((round(wx0, 2), round(y0, 2), round(wx1, 2), round(y1, 2), tok, round(conf, 4)))
    _ = has_wide_gap
    return words


_PROSE_DATE_OR_AMT_RE = re.compile(
    r"(?:\d[\d,]*\.\d{2}|\b\d{1,2}[-/](?:[01]?\d|[A-Za-z]{3})[-/]\d{2,4}\b)"
)


def _run_rapidocr_fast(
    ocr: Any,
    img_bgr: np.ndarray,
    use_cls: bool = False,
    allow_prose_skip: bool = False,
) -> Any:
    """
    Execute RapidOCR det -> optional wide-prose disclaimer skip -> rec.
    On trailing non-tabular pages (>= 12 boxes, >= 10 full-width lines, <= 2 right-column cells),
    samples 5 boxes first; if none contain dates or decimal amounts, skips recognizing 50+ wide legal prose boxes.
    """
    if not allow_prose_skip or use_cls or not hasattr(ocr, "auto_text_det"):
        result, _ = ocr(img_bgr, use_cls=use_cls)
        return result

    img_loaded = ocr.load_img(img_bgr)
    raw_h, raw_w = img_loaded.shape[:2]
    img_p, ratio_h, ratio_w = ocr.preprocess(img_loaded)
    op_record: Dict[str, Any] = {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
    img_p, op_record = ocr.maybe_add_letterbox(img_p, op_record)
    dt_boxes, det_elapse = ocr.auto_text_det(img_p)
    if dt_boxes is None:
        return None

    proc_w = max(1.0, float(img_p.shape[1]))
    wide_cnt = 0
    right_narrow_cnt = 0
    for box in dt_boxes:
        xs = [float(p[0]) for p in box]
        x0, x1 = min(xs), max(xs)
        bw = x1 - x0
        if bw > 0.62 * proc_w:
            wide_cnt += 1
        elif x0 > 0.52 * proc_w and bw < 0.25 * proc_w:
            right_narrow_cnt += 1

    target_boxes = dt_boxes
    if len(dt_boxes) >= 12 and wide_cnt >= 10 and right_narrow_cnt <= 2:
        n = len(dt_boxes)
        sample_idxs = sorted({0, 1, 2, max(0, n // 2), min(n - 1, n // 2 + 1)})
        sample_boxes = [dt_boxes[i] for i in sample_idxs if i < n]
        sample_crops = ocr.get_crop_img_list(img_p, sample_boxes)
        sample_rec, _ = ocr.text_rec(sample_crops, False)
        has_tx_signal = any(_PROSE_DATE_OR_AMT_RE.search(str(txt or "")) for txt, _ in (sample_rec or []))
        if not has_tx_signal:
            origin_samples = ocr._get_origin_points(sample_boxes, op_record, raw_h, raw_w)
            ocr_res, _ = ocr.get_final_res(origin_samples, None, sample_rec, det_elapse, 0.0, 0.0)
            return ocr_res

    crop_imgs = ocr.get_crop_img_list(img_p, target_boxes)
    rec_res, rec_elapse = ocr.text_rec(crop_imgs, False)
    origin_boxes = ocr._get_origin_points(target_boxes, op_record, raw_h, raw_w)
    ocr_res, _ = ocr.get_final_res(origin_boxes, None, rec_res, det_elapse, 0.0, rec_elapse)
    return ocr_res


def _run_rapidocr_on_bgr(
    img_bgr: np.ndarray,
    page_w: float,
    page_h: float,
    clip_offset_pt: Tuple[float, float] = (0.0, 0.0),
    clip_size_pt: Optional[Tuple[float, float]] = None,
    use_cls: bool = False,
    allow_prose_skip: bool = False,
) -> Tuple[List[Tuple[float, float, float, float, str, float]], float, int, str]:
    """Run RapidOCR (or PaddleOCR / Tesseract fallback) on a BGR image."""
    ih, iw = img_bgr.shape[:2]
    target_w = clip_size_pt[0] if clip_size_pt else page_w
    target_h = clip_size_pt[1] if clip_size_pt else page_h
    sx = target_w / max(1.0, float(iw))
    sy = target_h / max(1.0, float(ih))
    ox, oy = clip_offset_pt

    words: List[Tuple[float, float, float, float, str, float]] = []
    confs: List[float] = []
    engine_used = "rapidocr_ppocr_v4"

    try:
        ocr = _get_rapid_ocr()
        result = _run_rapidocr_fast(ocr, img_bgr, use_cls=use_cls, allow_prose_skip=allow_prose_skip)
        if result:
            for item in result:
                box, text, score = item[0], item[1], float(item[2])
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                x0 = ox + min(xs) * sx
                x1 = ox + max(xs) * sx
                y0 = oy + min(ys) * sy
                y1 = oy + max(ys) * sy
                confs.append(score)
                words.extend(_split_ocr_box_into_words(x0, y0, x1, y1, text, score))
    except Exception:
        # Try PaddleOCR if installed, else Tesseract if available
        try:
            pocr = _get_paddle_ocr()
            res = pocr.ocr(img_bgr, cls=True)
            engine_used = "paddleocr"
            for line_list in (res or []):
                for item in (line_list or []):
                    box = item[0]
                    text, score = item[1][0], float(item[1][1])
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                    x0 = ox + min(xs) * sx
                    x1 = ox + max(xs) * sx
                    y0 = oy + min(ys) * sy
                    y1 = oy + max(ys) * sy
                    confs.append(score)
                    words.extend(_split_ocr_box_into_words(x0, y0, x1, y1, text, score))
        except Exception:
            tess_words, tess_conf = _run_tesseract_on_bgr(img_bgr, target_w, target_h, clip_offset_pt)
            if tess_words:
                return tess_words, tess_conf, sum(1 for c in [w[5] for w in tess_words] if c < 0.7), "pytesseract"
            raise

    mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
    low_cnt = sum(1 for c in confs if c < 0.72)
    return words, mean_conf, low_cnt, engine_used


def _run_tesseract_on_bgr(
    img_bgr: np.ndarray,
    target_w: float,
    target_h: float,
    clip_offset_pt: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[List[Tuple[float, float, float, float, str, float]], float]:
    """Optional secondary OCR using Tesseract when installed on the host."""
    tess_cmd = _find_tesseract_cmd()
    if not tess_cmd:
        return [], 0.0
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = tess_cmd
        ih, iw = img_bgr.shape[:2]
        sx = target_w / max(1.0, float(iw))
        sy = target_h / max(1.0, float(ih))
        ox, oy = clip_offset_pt
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)
        words: List[Tuple[float, float, float, float, str, float]] = []
        confs: List[float] = []
        n = len(data.get("text", []))
        for i in range(n):
            txt = str(data["text"][i] or "").strip()
            if not txt:
                continue
            c = float(data["conf"][i])
            conf_norm = max(0.0, min(1.0, c / 100.0)) if c >= 0 else 0.5
            x0 = ox + float(data["left"][i]) * sx
            y0 = oy + float(data["top"][i]) * sy
            x1 = x0 + float(data["width"][i]) * sx
            y1 = y0 + float(data["height"][i]) * sy
            confs.append(conf_norm)
            words.append((round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2), txt, round(conf_norm, 4)))
        mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
        return words, mean_conf
    except Exception:
        return [], 0.0


def ocr_pdf_pages_local(
    pdf_bytes: bytes,
    page_numbers: Optional[List[int]] = None,
    zoom: float = 2.0,
    use_cache: bool = True,
) -> List[PageOCRResult]:
    """
    Run local OCR over specified 1-indexed pages (or all pages).
    Uses adaptive OpenCV preprocessing: tries 'raw' (or deskewed raw if tilted),
    and falls back to 'clahe_denoise' ONLY if raw yields poor confidence (<0.74)
    or sparse detections, keeping whichever produces higher OCR quality.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    targets = page_numbers if page_numbers is not None else list(range(1, total_pages + 1))
    results: List[PageOCRResult] = []

    try:
        total_targets = len(targets)
        for idx_t, pno in enumerate(targets, start=1):
            if pno < 1 or pno > total_pages:
                continue
            if total_targets > 5 and (idx_t == 1 or idx_t % 5 == 0 or idx_t == total_targets):
                print(f"[LocalOCR] Processing scanned page {pno} ({idx_t}/{total_targets})...", flush=True)
            page = doc[pno - 1]
            page_w = float(page.rect.width or 595.0)
            page_h = float(page.rect.height or 842.0)

            bgr_raw, img_sha, source_kind = _extract_page_image_bgr(doc, page, zoom=zoom)
            cache_key = f"ocr_{img_sha[:20]}_z{zoom:.1f}_{PREPROC_VERSION}"
            cache_path = CACHE_DIR / f"{cache_key}.json"
            if use_cache and cache_path.exists():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    cached["page_no"] = pno
                    results.append(PageOCRResult.from_cache_dict(cached))
                    continue
                except Exception:
                    pass

            # Check tilt once on raw image; only enable angle classifier if PDF page itself is rotated
            page_rot = int(getattr(page, "rotation", 0) or 0)
            gray_raw = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2GRAY)
            skew = _estimate_skew_angle(gray_raw)
            mode_used = "deskew" if abs(skew) >= 0.45 else "raw"
            proc_img = _deskew_bgr(bgr_raw, skew) if abs(skew) >= 0.45 else bgr_raw

            words, mean_conf, low_cnt, engine_used = _run_rapidocr_on_bgr(
                proc_img, page_w, page_h, use_cls=(page_rot != 0), allow_prose_skip=(pno >= 3)
            )

            # Adaptive quality guard: try CLAHE+denoise only when raw quality is weak or sparse
            if mean_conf < 0.66 or len(words) < 6:
                # Avoid re-running full CLAHE on detected disclaimer/prose skips that yielded >=3 readable words
                if pno >= 3 and len(words) >= 3 and mean_conf >= 0.78:
                    pass
                else:
                    clahe_img, _ = preprocess_bgr_image(bgr_raw, mode="clahe_denoise")
                    w2, mc2, lc2, eng2 = _run_rapidocr_on_bgr(
                        clahe_img, page_w, page_h, use_cls=(page_rot != 0), allow_prose_skip=(pno >= 3)
                    )
                    if (len(w2) > len(words) * 1.15) or (mc2 > mean_conf + 0.03 and len(w2) >= len(words) * 0.85):
                        words, mean_conf, low_cnt, engine_used = w2, mc2, lc2, eng2
                        mode_used = "clahe_denoise"

            res = PageOCRResult(
                page_no=pno,
                page_width=round(page_w, 2),
                page_height=round(page_h, 2),
                words=words,
                mean_confidence=mean_conf,
                low_conf_count=low_cnt,
                engine=engine_used,
                preprocessing=mode_used,
                zoom=zoom,
                image_sha256=img_sha,
                source_kind=source_kind,
                img_width=int(bgr_raw.shape[1]),
                img_height=int(bgr_raw.shape[0]),
                skew_angle_deg=skew,
            )

            if use_cache and words:
                try:
                    cache_path.write_text(json.dumps(res.to_cache_dict()), encoding="utf-8")
                except Exception:
                    pass

            results.append(res)
    finally:
        doc.close()

    return results


def ocr_crop_region_highres(
    pdf_bytes: bytes,
    page_no: int,
    bbox_pdf: Tuple[float, float, float, float],
    zoom: float = 3.5,
    doc: Optional[fitz.Document] = None,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """
    Stage-A local high-resolution retry on a specific PDF coordinate bounding box.
    Tests both raw high-res crop and CLAHE+sharpened crop (+ optional Tesseract)
    and returns the highest-confidence words and joined text.
    """
    own_doc = doc is None
    if own_doc:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_no < 1 or page_no > len(doc):
            return {"text": "", "words": [], "confidence": 0.0, "engine": "none"}
        page = doc[page_no - 1]
        pw = float(page.rect.width or 595.0)
        ph = float(page.rect.height or 842.0)
        x0 = max(0.0, float(bbox_pdf[0]) - 6.0)
        y0 = max(0.0, float(bbox_pdf[1]) - 4.0)
        x1 = min(pw, float(bbox_pdf[2]) + 6.0)
        y1 = min(ph, float(bbox_pdf[3]) + 4.0)
        clip = fitz.Rect(x0, y0, x1, y1)
        if clip.is_empty or clip.width < 4 or clip.height < 4:
            return {"text": "", "words": [], "confidence": 0.0, "engine": "none"}

        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR) if pix.n >= 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

        w1, mc1, _, eng1 = _run_rapidocr_on_bgr(
            bgr, pw, ph, clip_offset_pt=(x0, y0), clip_size_pt=(clip.width, clip.height)
        )
        best_w, best_mc, best_eng = w1, mc1, eng1
        clahe_thresh = 0.62 if fast_mode else 0.72
        if not w1 or mc1 < clahe_thresh:
            clahe_img, _ = preprocess_bgr_image(bgr, mode="clahe_denoise")
            w2, mc2, _, eng2 = _run_rapidocr_on_bgr(
                clahe_img, pw, ph, clip_offset_pt=(x0, y0), clip_size_pt=(clip.width, clip.height)
            )
            if w2 and (not w1 or (mc2 > mc1 and len(w2) >= len(w1))):
                best_w, best_mc, best_eng = w2, mc2, eng2

        if not fast_mode and (not best_w or best_mc < 0.65):
            tess_w, tess_mc = _run_tesseract_on_bgr(bgr, clip.width, clip.height, clip_offset_pt=(x0, y0))
            if tess_w and (not best_w or tess_mc > best_mc + 0.08):
                best_w, best_mc, best_eng = tess_w, tess_mc, "pytesseract"

        sorted_w = sorted(best_w, key=lambda w: (round(w[1] / 6.0), w[0]))
        joined = " ".join(w[4] for w in sorted_w).strip()
        return {
            "text": joined,
            "words": best_w,
            "confidence": best_mc,
            "engine": best_eng,
        }
    finally:
        if own_doc and doc is not None:
            doc.close()


def _group_ocr_words_into_lines(
    words: List[Tuple[float, float, float, float, str, float]],
    y_tol: float = 5.5,
) -> List[Dict[str, Any]]:
    """Group word tuples (x0,y0,x1,y1,text,conf) into horizontally sorted Y-lines."""
    if not words:
        return []
    ordered = sorted(words, key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    lines: List[Dict[str, Any]] = []
    cur: List[Tuple[float, float, float, float, str, float]] = []
    cur_yc = 0.0

    def _flush(items: List[Tuple[float, float, float, float, str, float]]):
        if not items:
            return
        s_items = sorted(items, key=lambda w: w[0])
        lines.append({
            "words": s_items,
            "text": " ".join(w[4] for w in s_items).strip(),
            "y0": min(w[1] for w in s_items),
            "y1": max(w[3] for w in s_items),
            "yc": sum((w[1] + w[3]) / 2.0 for w in s_items) / len(s_items),
            "x0": min(w[0] for w in s_items),
            "x1": max(w[2] for w in s_items),
        })

    for w in ordered:
        yc = (w[1] + w[3]) / 2.0
        if not cur or abs(yc - cur_yc) <= y_tol:
            cur.append(w)
            cur_yc = sum((x[1] + x[3]) / 2.0 for x in cur) / len(cur)
        else:
            _flush(cur)
            cur = [w]
            cur_yc = yc
    _flush(cur)
    return lines


def extract_scanned_summary_and_meta(
    ocr_pages: List[PageOCRResult],
) -> Dict[str, Any]:
    """
    Independently inspect OCR word boxes across all pages to extract:
      - Printed Statement Summary totals & counts (Opening Balance, Closing Balance,
        Dr Count, Cr Count, Debits, Credits) with source_page and bbox.
      - Bank metadata (bank_name, ifsc, account_number, account_holder_name,
        period_start, period_end).
    Uses generic geometric alignment so both 2-row table summaries and inline
    'Label : Value' summaries work across banks without hardcoding any bank values.
    """
    summary: Dict[str, Any] = {
        "opening_balance": None,
        "closing_balance": None,
        "total_debits": None,
        "total_credits": None,
        "debit_count": None,
        "credit_count": None,
        "source_page": None,
        "bbox": None,
    }
    meta: Dict[str, Any] = {
        "bank_name": None,
        "ifsc": None,
        "account_number": None,
        "account_holder_name": None,
        "period_start": None,
        "period_end": None,
        "account_open_date": None,
    }

    # --- 1. Metadata scan (header/account-info/branch sections only; NEVER transaction narrations) ---
    if ocr_pages:
        from app.lending_rules import (
            _extract_header_ifscs,
            _match_bank_from_header_text,
            extract_header_and_branch_text,
        )

        p1_lines = _group_ocr_words_into_lines(ocr_pages[0].words, y_tol=5.5)
        full_p1 = "\n".join(ln["text"] for ln in p1_lines)
        p1_parts = extract_header_and_branch_text(full_p1)
        p1_hdr_text = p1_parts["header_text"] or "\n".join(ln["text"] for ln in p1_lines[:15])
        p1_branch_text = p1_parts["branch_text"]

        last_branch_text = ""
        if len(ocr_pages) > 1:
            last_lines = _group_ocr_words_into_lines(ocr_pages[-1].words, y_tol=5.5)
            last_parts = extract_header_and_branch_text("\n".join(ln["text"] for ln in last_lines))
            last_branch_text = "\n".join(
                t for t in (last_parts["header_text"], last_parts["branch_text"]) if t
            )

        hdr_scope = "\n".join(t for t in (p1_hdr_text, p1_branch_text, last_branch_text) if t)
        hdr_scope_norm = re.sub(r"(?i)(^|[\s/\-]|\d{2})0ct(?=$|[\s/\-]|\d{2,4})", r"\1Oct", hdr_scope)

        # Match bank name from header/logo text FIRST before falling back to IFSC
        _, hdr_bank_name = _match_bank_from_header_text(hdr_scope)
        if not hdr_bank_name:
            bank_m = re.search(r"\b([A-Z][A-Z\s&]{2,30}\bBANK(?:\s+(?:LTD|LIMITED|OF\s+INDIA))?)\b", p1_hdr_text)
            if bank_m and "STATEMENT" not in bank_m.group(1).upper():
                hdr_bank_name = bank_m.group(1).strip()

        hdr_ifscs = _extract_header_ifscs(p1_hdr_text, "\n".join(t for t in (p1_branch_text, last_branch_text) if t))
        if hdr_ifscs:
            # Prefer an IFSC matching the header bank if multiple appear in header/branch
            hdr_bcode, _ = _match_bank_from_header_text(hdr_scope)
            chosen_ifsc = next(
                (c for c, _ in hdr_ifscs if hdr_bcode and c[:4] == hdr_bcode),
                hdr_ifscs[0][0],
            )
            meta["ifsc"] = chosen_ifsc

        # Period: Statement From : DD/MM/YYYY To : DD/MM/YYYY or standalone '01 Oct2026-31Oct2026'
        per_m = re.search(
            r"(?:From|Period)\s*[:\-]?\s*(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}\s*[A-Za-z]{3,9}\s*\d{2,4})"
            r"\s*(?:To|to|-|–)\s*[:\-]?\s*(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}\s*[A-Za-z]{3,9}\s*\d{2,4})",
            hdr_scope_norm,
            re.IGNORECASE,
        )
        if not per_m:
            top_p1 = "\n".join(ln["text"] for ln in p1_lines[:8])
            top_p1_norm = re.sub(r"(?i)(^|[\s/\-]|\d{2})0ct(?=$|[\s/\-]|\d{2,4})", r"\1Oct", top_p1)
            per_m = re.search(
                r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}\s*[A-Za-z]{3,9}\s*\d{2,4})"
                r"\s*(?:To|to|-|–)\s*"
                r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}\s*[A-Za-z]{3,9}\s*\d{2,4})",
                top_p1_norm,
                re.IGNORECASE,
            )
        if per_m:
            meta["period_start"] = _normalize_date(per_m.group(1))
            meta["period_end"] = _normalize_date(per_m.group(2))

        acc_m = re.search(r"(?:Account\s*(?:No\.?|Number|#)|A/c\s*No\.?)\s*[:\-]?\s*([X\*\d]{6,20})", hdr_scope, re.IGNORECASE)
        if acc_m:
            meta["account_number"] = acc_m.group(1).strip()

        open_m = re.search(r"A/C\s*Open\s*Date\s*[:\-]?\s*(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})", hdr_scope, re.IGNORECASE)
        if open_m:
            meta["account_open_date"] = _normalize_date(open_m.group(1))

        # Use header bank name if found; only fall back to header-verified IFSC registry if bank name absent
        if hdr_bank_name:
            meta["bank_name"] = hdr_bank_name
        elif meta["ifsc"]:
            from app.lending_rules import IFSC_BANK_REGISTRY
            meta["bank_name"] = IFSC_BANK_REGISTRY.get(meta["ifsc"][:4], None)

        for ln in p1_lines[:15]:
            m_hold = re.match(r"^(?:MR\.?|MRS\.?|MS\.?|SMT\.?|SHRI|M/S\.?)\s+([A-Z][A-Z\s\.]{3,45})$", ln["text"])
            if m_hold:
                meta["account_holder_name"] = m_hold.group(0).strip()
                break
        if not meta["account_holder_name"]:
            pw_p1 = float(getattr(ocr_pages[0], "page_width", 595.0) or 595.0)
            for ln in p1_lines[:10]:
                if re.search(r"Account\s*(?:No\.?|Number|#)|A/c\s*No\.?", ln["text"], re.IGNORECASE):
                    left_words = [w[4] for w in ln["words"] if w[2] < pw_p1 * 0.48 and not re.search(r"Account|Statement|CRN|\d", w[4], re.I)]
                    cand_name = " ".join(left_words).strip()
                    if 2 <= len(cand_name) <= 45 and all(ch.isalpha() or ch in " .'-" for ch in cand_name):
                        meta["account_holder_name"] = cand_name
                        break

    # --- 2. Statement Summary geometric search across pages (reverse order so last page wins first) ---
    summary_header_map = [
        ("opening_balance", re.compile(r"opening\s*(?:bal(?:ance)?)?", re.I)),
        ("debit_count", re.compile(r"(?:dr|debit)s?\s*count|no\.?\s*of\s*debits", re.I)),
        ("credit_count", re.compile(r"(?:cr|credit)s?\s*count|no\.?\s*of\s*credits", re.I)),
        ("total_debits", re.compile(r"^(?:total\s*)?debits?$|^total\s*withdrawals?$", re.I)),
        ("total_credits", re.compile(r"^(?:total\s*)?credits?$|^total\s*deposits?$", re.I)),
        ("closing_balance", re.compile(r"closing\s*(?:bal(?:ance)?)?", re.I)),
    ]

    for p in reversed(ocr_pages):
        lines = _group_ocr_words_into_lines(p.words, y_tol=5.5)
        summary_anchor_idx = None
        for idx, ln in enumerate(lines):
            low = ln["text"].lower()
            if "statement summary" in low or "account summary" in low:
                summary_anchor_idx = idx
                break

        search_start = summary_anchor_idx if summary_anchor_idx is not None else max(0, len(lines) - 18)
        sub_lines = lines[search_start:]

        # Pattern A: Two-row horizontal table (Header label row + Numeric value row immediately below)
        for i in range(len(sub_lines) - 1):
            hdr_line = sub_lines[i]
            val_line = sub_lines[i + 1]
            # Cluster adjacent words in header row into multi-word labels (gap <= 14pt)
            hdr_clusters: List[Dict[str, Any]] = []
            for w in hdr_line["words"]:
                if not hdr_clusters or (w[0] - hdr_clusters[-1]["x1"]) > 14.0:
                    hdr_clusters.append({"x0": w[0], "x1": w[2], "y0": w[1], "y1": w[3], "text": w[4]})
                else:
                    hdr_clusters[-1]["x1"] = max(hdr_clusters[-1]["x1"], w[2])
                    hdr_clusters[-1]["text"] += " " + w[4]

            matched_cols: List[Tuple[str, float, float]] = []
            for hc in hdr_clusters:
                lbl = hc["text"].strip()
                xc = (hc["x0"] + hc["x1"]) / 2.0
                for key, pat in summary_header_map:
                    if pat.search(lbl):
                        matched_cols.append((key, hc["x0"], hc["x1"], xc))
                        break

            matched_keys = {m[0] for m in matched_cols}
            min_cols = 2 if (summary_anchor_idx is not None and "opening_balance" in matched_keys and "closing_balance" in matched_keys) else 3
            if len(matched_cols) >= min_cols:
                # Match tokens in val_line (and possibly i+2 if wrapped) by nearest X-center
                candidate_vals = list(val_line["words"])
                used_idx = set()
                for key, hx0, hx1, hxc in matched_cols:
                    best_vi = None
                    best_dist = 90.0
                    for vi, vw in enumerate(candidate_vals):
                        if vi in used_idx:
                            continue
                        vxc = (vw[0] + vw[2]) / 2.0
                        dist = abs(vxc - hxc)
                        # Check horizontal overlap or closeness
                        if (hx0 - 15.0 <= vxc <= hx1 + 50.0) or dist < best_dist:
                            if dist < best_dist:
                                best_dist = dist
                                best_vi = vi
                    if best_vi is not None:
                        used_idx.add(best_vi)
                        raw_val = candidate_vals[best_vi][4]
                        if key in ("debit_count", "credit_count"):
                            digits = re.sub(r"[^\d]", "", raw_val)
                            if digits:
                                summary[key] = int(digits)
                        else:
                            amt = _clean_amount(raw_val)
                            if amt is not None:
                                summary[key] = amt

                extracted_count = sum(1 for k in ("opening_balance", "closing_balance", "total_debits", "total_credits", "debit_count", "credit_count") if summary.get(k) is not None)
                if extracted_count >= 2:
                    summary["source_page"] = p.page_no
                    anchor_y0 = sub_lines[0]["y0"] if summary_anchor_idx is not None else hdr_line["y0"]
                    summary["bbox"] = [
                        round(min(hdr_line["x0"], val_line["x0"]), 2),
                        round(anchor_y0, 2),
                        round(max(hdr_line["x1"], val_line["x1"]), 2),
                        round(val_line["y1"], 2),
                    ]
                    return {"printed_summary": summary, "metadata": meta}

        # Pattern B: Inline Key : Value lines near end of statement
        if summary_anchor_idx is not None or p.page_no == len(ocr_pages):
            block_text = "\n".join(ln["text"] for ln in sub_lines)
            inline_hits = 0
            inline_pats = [
                ("opening_balance", r"opening\s*bal(?:ance)?\s*[:\-]?\s*(?:INR|RS\.?|₹)?\s*([\d,]+\.\d{2})"),
                ("closing_balance", r"closing\s*bal(?:ance)?\s*[:\-]?\s*(?:INR|RS\.?|₹)?\s*([\d,]+\.\d{2})"),
                ("total_debits", r"(?:total\s*debits?|total\s*withdrawal)\s*[:\-]?\s*(?:INR|RS\.?|₹)?\s*([\d,]+\.\d{2})"),
                ("total_credits", r"(?:total\s*credits?|total\s*deposit)\s*[:\-]?\s*(?:INR|RS\.?|₹)?\s*([\d,]+\.\d{2})"),
                ("debit_count", r"(?:dr|debit)\s*count\s*[:\-]?\s*(\d+)"),
                ("credit_count", r"(?:cr|credit)\s*count\s*[:\-]?\s*(\d+)"),
            ]
            for key, pat in inline_pats:
                m = re.search(pat, block_text, re.IGNORECASE)
                if m and summary[key] is None:
                    if key in ("debit_count", "credit_count"):
                        summary[key] = int(m.group(1))
                    else:
                        summary[key] = _clean_amount(m.group(1))
                    inline_hits += 1
            if inline_hits >= 2:
                summary["source_page"] = p.page_no
                summary["bbox"] = [
                    round(min(ln["x0"] for ln in sub_lines), 2),
                    round(sub_lines[0]["y0"], 2),
                    round(max(ln["x1"] for ln in sub_lines), 2),
                    round(sub_lines[-1]["y1"], 2),
                ]
                return {"printed_summary": summary, "metadata": meta}

    return {"printed_summary": summary, "metadata": meta}
