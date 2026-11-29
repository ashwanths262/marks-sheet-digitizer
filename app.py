import io
import json
import re
import time
from typing import Iterator

import numpy as np
import pypdfium2 as pdfium
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

try:
    from rapidocr import RapidOCR  # type: ignore

    HAS_OFFLINE_OCR = True
except ImportError:
    RapidOCR = None  # type: ignore
    HAS_OFFLINE_OCR = False

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"


def is_offline_ocr_available() -> bool:
    """Return True if local RapidOCR runtime is installed."""
    return HAS_OFFLINE_OCR


def create_offline_ocr_engine():
    """Initialize RapidOCR if available, else raise a clear error."""
    if not HAS_OFFLINE_OCR or RapidOCR is None:
        raise RuntimeError(
            "Offline OCR packages ('rapidocr' and 'onnxruntime') are not installed. "
            "Install them or use Cloud Gemini Vision."
        )
    return RapidOCR()


def estimate_skew_angle(img: Image.Image) -> float:
    """Estimate small tilt angle (-15 to +15 deg) using dark pixel spread."""
    gray = ImageOps.grayscale(img.copy())
    gray.thumbnail((900, 900))
    arr = np.asarray(gray, dtype=np.float32)
    dark_ys, dark_xs = np.where(arr < 150.0)
    if len(dark_xs) < 200:
        return 0.0

    coords = np.column_stack((dark_xs, dark_ys))
    centered = coords - coords.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    angle_deg = float(np.degrees(np.arctan2(principal[1], principal[0])))

    if angle_deg > 45.0:
        angle_deg -= 90.0
    elif angle_deg < -45.0:
        angle_deg += 90.0

    if abs(angle_deg) > 15.0 or eigvals[0] <= 1e-6:
        return 0.0
    return angle_deg


def orient_and_deskew(img: Image.Image, rotation_deg: int = 0, auto_deskew: bool = True) -> Image.Image:
    """Apply fixed 90-degree rotation and optional small-angle deskew."""
    work = img.copy()
    if rotation_deg in {90, 180, 270}:
        # PIL rotate is counter-clockwise; negate for clockwise rotation selection
        work = work.rotate(-rotation_deg, expand=True, fillcolor=(255, 255, 255))

    if auto_deskew:
        skew = estimate_skew_angle(work)
        if abs(skew) >= 0.4:
            work = work.rotate(skew, expand=True, fillcolor=(255, 255, 255))

    return work


def image_to_jpeg_bytes(
    img: Image.Image,
    mask_column: bool = False,
    mask_start: int = 25,
    mask_end: int = 72,
    max_dim: int = 2200,
    enhance_contrast: bool = False,
    rotation_deg: int = 0,
    auto_deskew: bool = True,
) -> bytes:
    """Orient, optionally enhance/mask, resize, and encode PIL Image as JPEG bytes."""
    work_img = orient_and_deskew(img, rotation_deg=rotation_deg, auto_deskew=auto_deskew)
    if enhance_contrast:
        work_img = ImageOps.grayscale(work_img)
        work_img = ImageEnhance.Contrast(work_img).enhance(1.4)
    if work_img.mode != "RGB":
        work_img = work_img.convert("RGB")
    if mask_column and mask_end > mask_start:
        w, h = work_img.size
        draw = ImageDraw.Draw(work_img)
        x0 = int(w * (mask_start / 100.0))
        x1 = int(w * (mask_end / 100.0))
        draw.rectangle([x0, 0, x1, h], fill=(255, 255, 255))

    work_img.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    quality = 85 if max_dim <= 1400 else 90
    work_img.save(buf, format="JPEG", quality=quality)
    data = buf.getvalue()
    work_img.close()
    buf.close()
    return data


def iter_upload_pages(
    uploaded_files,
    mask_column: bool = False,
    mask_start: int = 25,
    mask_end: int = 72,
    max_dim: int = 2200,
    pdf_scale: float = 2.0,
    page_limit: int = 15,
    enhance_contrast: bool = False,
    rotation_deg: int = 0,
    auto_deskew: bool = True,
    on_truncated_pdf=None,
) -> Iterator[tuple[str, bytes]]:
    """Yield (source_label, jpeg_bytes) page by page to keep peak memory bounded."""
    for f in uploaded_files:
        raw_bytes = f.getvalue()
        if f.name.lower().endswith(".pdf"):
            pdf = pdfium.PdfDocument(raw_bytes)
            total_pages = len(pdf)
            pages_to_render = min(total_pages, int(page_limit))
            if total_pages > pages_to_render and callable(on_truncated_pdf):
                on_truncated_pdf(f.name, total_pages, pages_to_render)
            try:
                for page_idx in range(pages_to_render):
                    page = pdf[page_idx]
                    pil_img = page.render(scale=pdf_scale).to_pil()
                    label = f"{f.name} (p.{page_idx + 1})"
                    jpeg_bytes = image_to_jpeg_bytes(
                        pil_img,
                        mask_column=mask_column,
                        mask_start=mask_start,
                        mask_end=mask_end,
                        max_dim=max_dim,
                        enhance_contrast=enhance_contrast,
                        rotation_deg=rotation_deg,
                        auto_deskew=auto_deskew,
                    )
                    pil_img.close()
                    page.close()
                    yield label, jpeg_bytes
            finally:
                pdf.close()
        else:
            pil_img = Image.open(io.BytesIO(raw_bytes))
            try:
                jpeg_bytes = image_to_jpeg_bytes(
                    pil_img,
                    mask_column=mask_column,
                    mask_start=mask_start,
                    mask_end=mask_end,
                    max_dim=max_dim,
                    enhance_contrast=enhance_contrast,
                    rotation_deg=rotation_deg,
                    auto_deskew=auto_deskew,
                )
            finally:
                pil_img.close()
            yield f.name, jpeg_bytes


def _map_offline_tokens(parts: list[str], column_layout: str) -> tuple[str, str, str] | None:
    """Map ordered horizontal tokens to (roll_no, name, marks) based on selected sheet layout."""
    cleaned_parts = [p.strip() for p in parts if p.strip()]
    if len(cleaned_parts) < 2:
        return None

    if column_layout == "Roll Left -> Marks Right":
        roll_val = cleaned_parts[0]
        last_tok = cleaned_parts[-1]
        if re.fullmatch(r"(?i)(ab|absent|na|-|\d+(\.\d+)?)", last_tok):
            marks_val = last_tok
            name_val = " ".join(cleaned_parts[1:-1]).strip() if len(cleaned_parts) > 2 else ""
        else:
            marks_val = ""
            name_val = " ".join(cleaned_parts[1:]).strip()
        return roll_val, name_val, marks_val

    if column_layout == "Roll Left -> Marks Mid -> Name Right":
        roll_val = cleaned_parts[0]
        marks_val = ""
        marks_idx = None
        for idx, tok in enumerate(cleaned_parts[1:], start=1):
            if re.fullmatch(r"(?i)(ab|absent|na|-|\d+(\.\d+)?)", tok):
                marks_val = tok
                marks_idx = idx
                break
        if marks_idx is not None:
            name_val = " ".join(cleaned_parts[marks_idx + 1 :]).strip()
        else:
            name_val = " ".join(cleaned_parts[1:]).strip()
        return roll_val, name_val, marks_val

    # Fallback: "Name Left -> Roll Mid -> Marks Right"
    marks_val = ""
    last_tok = cleaned_parts[-1]
    if re.fullmatch(r"(?i)(ab|absent|na|-|\d+(\.\d+)?)", last_tok):
        marks_val = last_tok
        body = cleaned_parts[:-1]
    else:
        body = cleaned_parts

    if len(body) >= 2:
        roll_val = body[-1]
        name_val = " ".join(body[:-1]).strip()
    else:
        roll_val = body[0]
        name_val = ""
    return roll_val, name_val, marks_val


def extract_offline_ocr(
    ocr_engine,
    source_label: str,
    img_bytes: bytes,
    column_layout: str = "Roll Left -> Marks Right",
) -> list[dict]:
    """Run local offline OCR and group detected boxes into rows."""
    pil_img = Image.open(io.BytesIO(img_bytes))
    try:
        result = ocr_engine(pil_img)
    finally:
        pil_img.close()

    raw_items = getattr(result, "boxes", None)
    texts = getattr(result, "txts", None)
    if raw_items is None or texts is None:
        return []

    tokens = []
    heights = []
    for box, text in zip(raw_items, texts):
        cleaned = str(text).strip()
        if not cleaned or len(box) < 4:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        box_h = max(ys) - min(ys)
        if box_h > 0:
            heights.append(box_h)
        tokens.append((cy, cx, cleaned))

    if not tokens:
        return []

    median_h = float(np.median(heights)) if heights else 18.0
    y_threshold = max(10.0, median_h * 0.65)
    tokens.sort(key=lambda item: item[0])

    rows_grouped: list[list[tuple[float, float, str]]] = []
    for tok in tokens:
        if not rows_grouped or abs(tok[0] - rows_grouped[-1][0][0]) > y_threshold:
            rows_grouped.append([tok])
        else:
            rows_grouped[-1].append(tok)

    extracted = []
    for grp in rows_grouped:
        grp.sort(key=lambda item: item[1])
        mapped = _map_offline_tokens([t[2] for t in grp], column_layout=column_layout)
        if mapped is None:
            continue
        roll_val, name_val, marks_val = mapped

        if roll_val.lower() in {"s.no", "sno", "roll", "roll_no", "roll no", "id"} and marks_val.lower() in {
            "",
            "marks",
            "mark",
            "score",
            "grade",
        }:
            continue

        extracted.append(
            {
                "source_file": source_label,
                "roll_no": roll_val,
                "name": name_val,
                "marks": marks_val,
            }
        )
    return extracted


def extract_with_gemini(client: genai.Client, source_label: str, img_bytes: bytes) -> list[dict]:
    """Extract roll_no, name, and marks from a single page image using Gemini with retry and fallback."""
    prompt = (
        "Extract every student row from this marks sheet table. "
        "Return ONLY a valid JSON array of objects with compact keys: "
        '{"r": "<roll_no or S.No>", "n": "<student_name>", "m": "<marks_or_grade>"}. '
        "Rules:\n"
        "1. Always extract the student's full name into 'n' (if no name column exists or it is blank, set 'n' to '').\n"
        "2. Map S.No or Roll Number to 'r'.\n"
        "3. Map Marks (or Grade / AB) to 'm'.\n"
        "4. Do not skip any rows or shift rows between columns. Output pure JSON only without markdown fences."
    )

    models_to_try = [PRIMARY_MODEL, FALLBACK_MODEL]
    last_error = None

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                raw_text = (response.text or "").strip()
                raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text)
                records = json.loads(raw_text)

                cleaned_rows = []
                for item in records:
                    if not isinstance(item, dict):
                        continue
                    roll_val = str(item.get("r", item.get("roll_no", ""))).strip()
                    name_val = str(item.get("n", item.get("name", item.get("student_name", "")))).strip()
                    marks_val = str(item.get("m", item.get("marks", ""))).strip()
                    cleaned_rows.append(
                        {
                            "source_file": source_label,
                            "roll_no": roll_val,
                            "name": name_val,
                            "marks": marks_val,
                        }
                    )
                return cleaned_rows
            except Exception as exc:
                last_error = exc
                time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Failed to process {source_label}: {last_error}")
