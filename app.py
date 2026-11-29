import hashlib
import io
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import streamlit as st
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

OUTPUT_COLUMNS = ["roll_no", "name", "marks"]
INTERNAL_COLUMNS = ["source_file", "roll_no", "name", "marks"]

DRAFTS_DIR = Path(".marks_drafts")
DRAFTS_DIR.mkdir(exist_ok=True)


def get_secret_or_env(key: str, default: str = "") -> str:
    env_val = os.environ.get(key, "")
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key, default)
        return str(secret_val) if secret_val is not None else default
    except Exception:
        return default


def inject_animated_background() -> None:
    """Inject a clean gradient backdrop and a subtle animated background graphic behind the app."""
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 50%, #f0f9ff 100%);
        }

        [data-testid="stHeader"] {
            background: rgba(248, 250, 252, 0.75);
            backdrop-filter: blur(8px);
        }

        .main .block-container {
            position: relative;
            z-index: 1;
            background: rgba(255, 255, 255, 0.82);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 16px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.05);
        }

        .bg-anim-layer {
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
            overflow: hidden;
        }

        .bg-orb {
            position: absolute;
            border-radius: 9999px;
            filter: blur(55px);
            opacity: 0.45;
            animation: floatOrb 14s ease-in-out infinite alternate;
        }

        .bg-orb-one {
            width: 340px;
            height: 340px;
            top: -80px;
            right: -60px;
            background: radial-gradient(circle, #93c5fd 0%, #c7d2fe 70%, transparent 100%);
        }

        .bg-orb-two {
            width: 280px;
            height: 280px;
            bottom: -70px;
            left: 12%;
            background: radial-gradient(circle, #bae6fd 0%, #ddd6fe 70%, transparent 100%);
            animation-duration: 18s;
            animation-direction: alternate-reverse;
        }

        .bg-mini-graphic {
            position: fixed;
            right: 28px;
            bottom: 24px;
            width: 112px;
            height: 112px;
            pointer-events: none;
            z-index: 0;
            opacity: 0.55;
            animation: gentleBob 6s ease-in-out infinite;
        }

        @keyframes floatOrb {
            0% {
                transform: translate(0px, 0px) scale(1);
            }
            100% {
                transform: translate(-28px, 24px) scale(1.08);
            }
        }

        @keyframes gentleBob {
            0%, 100% {
                transform: translateY(0px) rotate(0deg);
            }
            50% {
                transform: translateY(-8px) rotate(2deg);
            }
        }

        @media (prefers-reduced-motion: reduce) {
            .bg-orb, .bg-mini-graphic {
                animation: none;
            }
        }
        </style>

        <div class="bg-anim-layer" aria-hidden="true">
            <div class="bg-orb bg-orb-one"></div>
            <div class="bg-orb bg-orb-two"></div>
            <svg class="bg-mini-graphic" viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect x="18" y="16" width="84" height="88" rx="12" stroke="#6366f1" stroke-width="2.5" fill="rgba(255,255,255,0.55)"/>
                <line x1="32" y1="40" x2="88" y2="40" stroke="#3b82f6" stroke-width="2.5" stroke-linecap="round"/>
                <line x1="32" y1="58" x2="76" y2="58" stroke="#6366f1" stroke-width="2.5" stroke-linecap="round"/>
                <line x1="32" y1="76" x2="64" y2="76" stroke="#8b5cf6" stroke-width="2.5" stroke-linecap="round"/>
                <circle cx="84" cy="76" r="10" stroke="#2563eb" stroke-width="2.5" fill="rgba(191,219,254,0.45)"/>
                <path d="M80.5 76L83 78.5L88 73.5" stroke="#1d4ed8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )


def is_offline_ocr_available() -> bool:
    return HAS_OFFLINE_OCR


def create_offline_ocr_engine():
    if not HAS_OFFLINE_OCR or RapidOCR is None:
        raise RuntimeError("Offline OCR packages ('rapidocr' and 'onnxruntime') are not installed.")
    return RapidOCR()


def estimate_skew_angle(img: Image.Image) -> float:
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
    work = img.copy()
    if rotation_deg in {90, 180, 270}:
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


def normalize_editor_df(df: pd.DataFrame) -> pd.DataFrame:
    work = df.reset_index(drop=True).copy()
    for col in INTERNAL_COLUMNS:
        if col not in work.columns:
            work[col] = "manual" if col == "source_file" else ""

    work["source_file"] = (
        work["source_file"]
        .fillna("manual")
        .astype(str)
        .str.strip()
        .replace("", "manual")
    )
    work["roll_no"] = work["roll_no"].fillna("").astype(str).str.strip()
    work["name"] = work["name"].fillna("").astype(str).str.strip()
    work["marks"] = work["marks"].fillna("").astype(str).str.strip()
    return work[INTERNAL_COLUMNS]


def backfill_missing_names_from_roster(df: pd.DataFrame, roster_name_map: dict[str, str]) -> tuple[pd.DataFrame, int]:
    work = normalize_editor_df(df)
    if not roster_name_map:
        return work, 0

    filled_count = 0
    for idx in range(len(work)):
        r_val = work.loc[idx, "roll_no"]
        n_val = work.loc[idx, "name"]
        if not n_val and r_val in roster_name_map:
            work.loc[idx, "name"] = roster_name_map[r_val]
            filled_count += 1
    return work, filled_count


def check_errors(
    df: pd.DataFrame,
    min_val: float,
    max_val: float,
    expected_rolls: set[str] | None = None,
) -> list[str]:
    work = normalize_editor_df(df)
    marks_raw = work["marks"]
    numeric_marks = pd.to_numeric(marks_raw, errors="coerce")

    non_empty_rolls = work["roll_no"] != ""
    dup_mask = non_empty_rolls & work.duplicated(subset=["roll_no"], keep=False)

    warnings: list[str] = []
    present_rolls: set[str] = set()

    for idx in range(len(work)):
        issues: list[str] = []
        src_val = work.loc[idx, "source_file"]
        r_val = work.loc[idx, "roll_no"]
        n_val = work.loc[idx, "name"]
        m_raw = marks_raw.iloc[idx]
        m_num = numeric_marks.iloc[idx]

        if r_val:
            present_rolls.add(r_val)
            if not re.fullmatch(r"[A-Za-z0-9._/-]{1,25}", r_val):
                issues.append("suspicious roll_no format")
        else:
            issues.append("missing roll_no")

        if dup_mask.iloc[idx]:
            issues.append("duplicate roll_no")

        if not n_val:
            issues.append("missing name")
        elif len(n_val) < 2 or re.fullmatch(r"[^A-Za-z]+", n_val):
            issues.append("suspicious name text")

        if expected_rolls and r_val and r_val not in expected_rolls:
            issues.append("not in master roster")

        if m_raw.upper() in {"AB", "ABSENT", "NA", "-"}:
            issues.append("absent")
        elif pd.isna(m_num):
            issues.append("non-numeric marks")
        elif m_num < min_val or m_num > max_val:
            issues.append(f"marks outside {min_val}-{max_val}")

        if issues:
            warnings.append(f"Row {idx + 1} [{src_val}] (roll_no: '{r_val or '?'}'): {', '.join(issues)}")

    if expected_rolls:
        missing_from_sheet = sorted(expected_rolls - present_rolls)
        for missing_roll in missing_from_sheet:
            warnings.append(f"Missing roster roll_no: '{missing_roll}' not found in extracted rows")

    return warnings


def build_csv_bytes(df: pd.DataFrame) -> bytes:
    clean_df = normalize_editor_df(df)[OUTPUT_COLUMNS]
    return clean_df.to_csv(index=False).encode("utf-8")


def build_excel_bytes(df: pd.DataFrame) -> bytes | None:
    try:
        clean_df = normalize_editor_df(df)[OUTPUT_COLUMNS]
        out = io.BytesIO()
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            clean_df.to_excel(writer, index=False, sheet_name="Marks")
        return out.getvalue()
    except Exception:
        return None


# --- App Start ---
st.set_page_config(page_title="Lab & Quiz Marks Sheet Digitizer", layout="wide")
inject_animated_background()
st.title("Lab & Quiz Marks Sheet Digitizer")
st.caption("Digitize marks sheets locally with offline OCR or via Gemini Vision, validate rows, and export CSV/Excel.")

if "session_draft_id" not in st.session_state:
    st.session_state["session_draft_id"] = uuid.uuid4().hex[:10]

DRAFT_PATH = DRAFTS_DIR / f"draft_{st.session_state['session_draft_id']}.json"


@st.cache_resource
def get_cached_offline_engine():
    return create_offline_ocr_engine()


def save_local_draft(df: pd.DataFrame) -> None:
    try:
        payload = normalize_editor_df(df).to_dict(orient="records")
        DRAFT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def load_local_draft() -> pd.DataFrame | None:
    try:
        if DRAFT_PATH.exists():
            data = json.loads(DRAFT_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return pd.DataFrame(data)
    except Exception:
        pass
    return None


def clear_local_draft() -> None:
    try:
        if DRAFT_PATH.exists():
            DRAFT_PATH.unlink()
    except Exception:
        pass


def _notify_truncated_pdf(filename: str, total_pages: int, processed_pages: int) -> None:
    st.warning(f"{filename} has {total_pages} pages; processing first {processed_pages} pages.")


# --- Sidebar Settings ---
st.sidebar.header("Engine & Privacy Settings")
offline_available = is_offline_ocr_available()

engine_options = ["Cloud Gemini Vision (Higher Accuracy)"]
if offline_available:
    engine_options.insert(0, "Local Offline OCR (Private / No API Key)")

engine_mode = st.sidebar.radio("Extraction Engine", options=engine_options)
if not offline_available:
    st.sidebar.caption("Tip: Install `rapidocr` and `onnxruntime` to enable Local Offline OCR.")

is_offline = engine_mode.startswith("Local Offline OCR")
redact_names_for_cloud = False
mask_start_pct = 25
mask_end_pct = 72
enhance_offline_img = True
offline_layout = "Roll Left -> Marks Right"
api_key = ""
client = None

if is_offline:
    enhance_offline_img = st.sidebar.checkbox(
        "Boost contrast & grayscale for offline OCR",
        value=True,
        help="Improves text contrast on scanned/photographed sheets before CPU OCR.",
    )
    offline_layout = st.sidebar.selectbox(
        "Offline Column Order",
        options=[
            "Roll Left -> Marks Right",
            "Roll Left -> Marks Mid -> Name Right",
            "Name Left -> Roll Mid -> Marks Right",
        ],
    )
else:
    redact_names_for_cloud = st.sidebar.checkbox(
        "Mask column region before cloud upload",
        value=False,
        help="Blanks out a horizontal slice of the image before sending to Gemini.",
    )
    if redact_names_for_cloud:
        mask_start_pct = st.sidebar.slider("Mask Start (% width)", min_value=0, max_value=90, value=25, step=5)
        mask_end_pct = st.sidebar.slider(
            "Mask End (% width)",
            min_value=min(100, mask_start_pct + 5),
            max_value=100,
            value=max(min(100, mask_start_pct + 5), 72),
            step=5,
        )

    api_key = get_secret_or_env("GEMINI_API_KEY", "")
    if not api_key:
        api_key = st.sidebar.text_input("Enter Gemini API Key", type="password")

    if not api_key:
        st.warning("Please provide your GEMINI_API_KEY or switch to 'Local Offline OCR' for offline/private use.")
        st.stop()

    client = genai.Client(api_key=api_key)

st.sidebar.header("Orientation & Memory Limits")
rotation_deg = st.sidebar.selectbox("Manual Rotation", options=[0, 90, 180, 270], index=0)
auto_deskew = st.sidebar.checkbox("Auto-deskew slight page tilt", value=True)
max_pdf_pages = st.sidebar.number_input(
    "Max Pages per PDF",
    min_value=1,
    max_value=100,
    value=15,
    help="Caps rendered PDF pages to prevent high RAM usage on large scanned PDFs.",
)
show_previews = st.sidebar.checkbox(
    "Render page previews in UI",
    value=False,
    help="Keep off for large multi-page batches to save browser and server memory.",
)

st.sidebar.header("Validation Settings")
max_marks = st.sidebar.number_input("Maximum Marks", min_value=1, max_value=1000, value=100)
min_marks = st.sidebar.number_input("Minimum Marks", min_value=0, max_value=100, value=0)
roster_file = st.sidebar.file_uploader("Optional Master Roster CSV (roll_no, optional name)", type=["csv"])

roster_rolls: set[str] = set()
roster_name_map: dict[str, str] = {}
if roster_file is not None:
    try:
        roster_df = pd.read_csv(roster_file)
        roll_col = next(
            (c for c in roster_df.columns if c.strip().lower() in {"roll_no", "roll", "reg_no", "id"}),
            None,
        )
        name_col = next(
            (c for c in roster_df.columns if c.strip().lower() in {"name", "student_name", "student name"}),
            None,
        )
        if roll_col:
            for _, r_row in roster_df.iterrows():
                r_key = str(r_row[roll_col]).strip() if pd.notna(r_row[roll_col]) else ""
                if not r_key:
                    continue
                roster_rolls.add(r_key)
                if name_col and pd.notna(r_row[name_col]):
                    n_val = str(r_row[name_col]).strip()
                    if n_val and r_key not in roster_name_map:
                        roster_name_map[r_key] = n_val
            st.sidebar.success(f"Loaded {len(roster_rolls)} roster roll numbers.")
        else:
            st.sidebar.warning("No 'roll_no' column found in roster CSV.")
    except Exception as exc:
        st.sidebar.error(f"Could not read roster CSV: {exc}")

# --- Recover Session Draft If Available ---
if "extracted_df" not in st.session_state:
    saved_draft = load_local_draft()
    if saved_draft is not None:
        st.session_state["extracted_df"] = normalize_editor_df(saved_draft)

# --- File Uploader & Streaming Extraction ---
uploaded_files = st.file_uploader(
    "Upload Marks Sheet Files (JPG, JPEG, PNG, PDF)",
    type=["jpg", "jpeg", "png", "pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    target_max_dim = 1280 if is_offline else 2200
    pdf_scale = 1.35 if is_offline else 2.0

    files_sig = hashlib.sha256(
        "|".join(f"{f.name}_{f.size}" for f in uploaded_files).encode("utf-8")
    ).hexdigest()[:12]

    current_config_key = (
        f"{engine_mode}_{redact_names_for_cloud}_{mask_start_pct}_{mask_end_pct}_"
        f"{enhance_offline_img}_{offline_layout}_{rotation_deg}_{auto_deskew}_"
        f"{target_max_dim}_{pdf_scale}_{max_pdf_pages}_{files_sig}"
    )
    if st.session_state.get("last_config_key") != current_config_key:
        st.session_state["last_config_key"] = current_config_key
        st.session_state.pop("extracted_df", None)
        st.session_state.pop("raw_extracted_df", None)

    if show_previews:
        with st.expander("Preview Uploaded Pages", expanded=False):
            cols = st.columns(3)
            for idx, (label, img_bytes) in enumerate(
                iter_upload_pages(
                    uploaded_files,
                    mask_column=redact_names_for_cloud,
                    mask_start=mask_start_pct,
                    mask_end=mask_end_pct,
                    max_dim=target_max_dim,
                    pdf_scale=pdf_scale,
                    page_limit=int(max_pdf_pages),
                    enhance_contrast=is_offline and enhance_offline_img,
                    rotation_deg=int(rotation_deg),
                    auto_deskew=auto_deskew,
                    on_truncated_pdf=_notify_truncated_pdf,
                )
            ):
                cols[idx % 3].image(img_bytes, caption=label, use_container_width=True)

    if st.button("Extract & Digitize Marks", type="primary") or "extracted_df" in st.session_state:
        if "extracted_df" not in st.session_state:
            with st.spinner(f"Streaming & extracting pages using {engine_mode}..."):
                all_rows = []
                errors = []
                page_stream = iter_upload_pages(
                    uploaded_files,
                    mask_column=redact_names_for_cloud,
                    mask_start=mask_start_pct,
                    mask_end=mask_end_pct,
                    max_dim=target_max_dim,
                    pdf_scale=pdf_scale,
                    page_limit=int(max_pdf_pages),
                    enhance_contrast=is_offline and enhance_offline_img,
                    rotation_deg=int(rotation_deg),
                    auto_deskew=auto_deskew,
                    on_truncated_pdf=_notify_truncated_pdf,
                )

                if is_offline:
                    ocr_engine = get_cached_offline_engine()
                    for label, fbytes in page_stream:
                        try:
                            all_rows.extend(
                                extract_offline_ocr(ocr_engine, label, fbytes, column_layout=offline_layout)
                            )
                        except Exception as e:
                            errors.append(str(e))
                else:
                    batch: list[tuple[str, bytes]] = []
                    for item in page_stream:
                        batch.append(item)
                        if len(batch) == 3:
                            with ThreadPoolExecutor(max_workers=3) as executor:
                                futures = [
                                    executor.submit(extract_with_gemini, client, lbl, bts)
                                    for lbl, bts in batch
                                ]
                                for fut in futures:
                                    try:
                                        all_rows.extend(fut.result())
                                    except Exception as e:
                                        errors.append(str(e))
                            batch.clear()

                    if batch:
                        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
                            futures = [
                                executor.submit(extract_with_gemini, client, lbl, bts)
                                for lbl, bts in batch
                            ]
                            for fut in futures:
                                try:
                                    all_rows.extend(fut.result())
                                except Exception as e:
                                    errors.append(str(e))

                for err in errors:
                    st.error(err)

                if all_rows:
                    raw_df = pd.DataFrame(all_rows)[INTERNAL_COLUMNS]
                    working_df, auto_filled = backfill_missing_names_from_roster(raw_df, roster_name_map)
                    st.session_state["raw_extracted_df"] = raw_df.copy()
                    st.session_state["extracted_df"] = working_df.copy()
                    save_local_draft(working_df)
                    if auto_filled > 0:
                        st.info(f"Auto-filled {auto_filled} missing student name(s) from the Master Roster CSV.")

if "extracted_df" in st.session_state and not st.session_state["extracted_df"].empty:
    st.subheader("Verify & Edit Extracted Data")

    col_reset, col_clear = st.columns([1, 1])
    with col_reset:
        if st.button("Reset Manual Edits"):
            if "raw_extracted_df" in st.session_state:
                restored_df, _ = backfill_missing_names_from_roster(
                    st.session_state["raw_extracted_df"].copy(),
                    roster_name_map,
                )
                st.session_state["extracted_df"] = restored_df
                st.session_state.pop("marks_editor", None)
                save_local_draft(restored_df)
                st.rerun()
    with col_clear:
        if st.button("Clear Saved Draft"):
            clear_local_draft()
            st.session_state.pop("extracted_df", None)
            st.session_state.pop("raw_extracted_df", None)
            st.session_state.pop("marks_editor", None)
            st.rerun()

    base_df = normalize_editor_df(st.session_state["extracted_df"])

    edited_full_df = st.data_editor(
        base_df,
        num_rows="dynamic",
        use_container_width=True,
        column_order=OUTPUT_COLUMNS,
        key="marks_editor",
    )

    synced_df = normalize_editor_df(edited_full_df)
    st.session_state["extracted_df"] = synced_df.copy()
    save_local_draft(synced_df)

    row_warnings = check_errors(
        synced_df,
        min_marks,
        max_marks,
        expected_rolls=roster_rolls if roster_rolls else None,
    )

    c1, c2 = st.columns(2)
    c1.metric("Total Rows Extracted", len(synced_df))
    c2.metric("Validation Flags", len(row_warnings))

    if row_warnings:
        with st.expander("Validation Warnings (Live)", expanded=True):
            for w in row_warnings:
                st.write(f"- {w}")

    csv_data = build_csv_bytes(synced_df)
    xlsx_bytes = build_excel_bytes(synced_df)

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download Final CSV",
            data=csv_data,
            file_name="digitized_marks.csv",
            mime="text/csv",
            type="primary",
        )
    if xlsx_bytes is not None:
        with dl_col2:
            st.download_button(
                label="Download Final Excel (.xlsx)",
                data=xlsx_bytes,
                file_name="digitized_marks.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
