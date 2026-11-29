import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pypdfium2 as pdfium
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image

st.set_page_config(page_title="Lab & Quiz Marks Sheet Digitizer", layout="wide")
st.title("Lab & Quiz Marks Sheet Digitizer")
st.caption("Upload one or more handwritten/printed marks sheets (Images or PDF) to extract roll numbers, names, and marks into CSV.")

# --- API Key Setup ---
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if not api_key:
    api_key = st.sidebar.text_input("Enter Gemini API Key", type="password")

if not api_key:
    st.warning("Please provide your GEMINI_API_KEY in Streamlit secrets or the sidebar to continue.")
    st.stop()

client = genai.Client(api_key=api_key)

# --- Sidebar Settings ---
st.sidebar.header("Validation Settings")
max_marks = st.sidebar.number_input("Maximum Marks", min_value=1, max_value=1000, value=100)
min_marks = st.sidebar.number_input("Minimum Marks", min_value=0, max_value=100, value=0)

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"

OUTPUT_COLUMNS = ["roll_no", "name", "marks"]
INTERNAL_COLUMNS = ["source_file", "roll_no", "name", "marks"]


def image_to_jpeg_bytes(img: Image.Image) -> bytes:
    """Convert PIL Image to RGB and resize up to 2200px to keep dense handwriting legible."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((2200, 2200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def prepare_upload_items(uploaded_files) -> list[tuple[str, bytes]]:
    """Convert uploaded images and multi-page PDFs into (label, jpeg_bytes) pairs."""
    prepared = []
    for f in uploaded_files:
        raw_bytes = f.getvalue()
        if f.name.lower().endswith(".pdf"):
            pdf = pdfium.PdfDocument(raw_bytes)
            for page_idx in range(len(pdf)):
                page = pdf[page_idx]
                pil_img = page.render(scale=2.0).to_pil()
                label = f"{f.name} (p.{page_idx + 1})"
                prepared.append((label, image_to_jpeg_bytes(pil_img)))
        else:
            pil_img = Image.open(io.BytesIO(raw_bytes))
            prepared.append((f.name, image_to_jpeg_bytes(pil_img)))
    return prepared


def extract_from_single_image(source_label: str, img_bytes: bytes) -> list[dict]:
    """Extract roll_no, name, and marks from a single page image with retry and model fallback."""
    prompt = (
        "Extract every student row from this marks sheet table. "
        "Return ONLY a valid JSON array of objects with compact keys: "
        '{"r": "<roll_no or S.No>", "n": "<student_name>", "m": "<marks_or_grade>"}. '
        "Rules:\n"
        "1. Always extract the student's full name into 'n' (if no name column exists on the sheet, set 'n' to '').\n"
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


def check_errors(df: pd.DataFrame, min_val: float, max_val: float) -> list[str]:
    """Validate rows for duplicate roll numbers, missing names, and out-of-range/invalid marks."""
    work = df.reset_index(drop=True).copy()
    for col in INTERNAL_COLUMNS:
        if col not in work.columns:
            work[col] = ""

    work["source_file"] = work["source_file"].fillna("manual").astype(str).str.strip()
    work["roll_no"] = work["roll_no"].fillna("").astype(str).str.strip()
    work["name"] = work["name"].fillna("").astype(str).str.strip()
    marks_raw = work["marks"].fillna("").astype(str).str.strip()
    numeric_marks = pd.to_numeric(marks_raw, errors="coerce")

    non_empty_rolls = work["roll_no"] != ""
    dup_mask = non_empty_rolls & work.duplicated(subset=["roll_no"], keep=False)

    warnings = []
    for idx in range(len(work)):
        issues = []
        src_val = work.loc[idx, "source_file"] or "manual"
        r_val = work.loc[idx, "roll_no"]
        n_val = work.loc[idx, "name"]
        m_raw = marks_raw.iloc[idx]
        m_num = numeric_marks.iloc[idx]

        if not r_val:
            issues.append("missing roll_no")
        if dup_mask.iloc[idx]:
            issues.append("duplicate roll_no")
        if not n_val:
            issues.append("missing name")

        if m_raw.upper() in {"AB", "ABSENT", "NA", "-"}:
            issues.append("absent")
        elif pd.isna(m_num):
            issues.append("non-numeric marks")
        elif m_num < min_val or m_num > max_val:
            issues.append(f"marks outside {min_val}-{max_val}")

        if issues:
            warnings.append(f"Row {idx + 1} [{src_val}] (roll_no: '{r_val or '?'}'): {', '.join(issues)}")

    return warnings


# --- File Uploader & Session State ---
uploaded_files = st.file_uploader(
    "Upload Marks Sheet Files (JPG, JPEG, PNG, PDF)",
    type=["jpg", "jpeg", "png", "pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    current_file_keys = [f"{f.name}_{f.size}" for f in uploaded_files]
    if st.session_state.get("last_uploaded_keys") != current_file_keys:
        st.session_state["last_uploaded_keys"] = current_file_keys
        st.session_state.pop("extracted_df", None)
        st.session_state.pop("prepared_pages", None)

    if "prepared_pages" not in st.session_state:
        st.session_state["prepared_pages"] = prepare_upload_items(uploaded_files)

    prepared_pages = st.session_state["prepared_pages"]

    with st.expander(f"Preview Uploaded Pages ({len(prepared_pages)})", expanded=False):
        cols = st.columns(min(len(prepared_pages), 3))
        for i, (label, img_bytes) in enumerate(prepared_pages):
            cols[i % 3].image(img_bytes, caption=label, use_container_width=True)

    if st.button("Extract & Digitize Marks", type="primary") or "extracted_df" in st.session_state:
        if "extracted_df" not in st.session_state:
            with st.spinner(f"Extracting data from {len(prepared_pages)} page(s)..."):
                all_rows = []
                errors = []

                with ThreadPoolExecutor(max_workers=min(3, len(prepared_pages))) as executor:
                    futures = [
                        executor.submit(extract_from_single_image, label, fbytes)
                        for label, fbytes in prepared_pages
                    ]
                    for fut in futures:
                        try:
                            all_rows.extend(fut.result())
                        except Exception as e:
                            errors.append(str(e))

                for err in errors:
                    st.error(err)

                if all_rows:
                    st.session_state["extracted_df"] = pd.DataFrame(all_rows)[INTERNAL_COLUMNS]

        if "extracted_df" in st.session_state and not st.session_state["extracted_df"].empty:
            base_df = st.session_state["extracted_df"][INTERNAL_COLUMNS].copy()

            st.subheader("Verify & Edit Extracted Data")
            edited_full_df = st.data_editor(
                base_df,
                num_rows="dynamic",
                use_container_width=True,
                column_order=OUTPUT_COLUMNS,
                key="marks_editor",
            )

            # Re-validate live edits so warnings and metrics always reflect current table state
            row_warnings = check_errors(edited_full_df, min_marks, max_marks)

            c1, c2 = st.columns(2)
            c1.metric("Total Rows Extracted", len(edited_full_df))
            c2.metric("Validation Flags", len(row_warnings))

            if row_warnings:
                with st.expander("Validation Warnings (Live)", expanded=True):
                    for w in row_warnings:
                        st.write(f"- {w}")

            export_df = edited_full_df[OUTPUT_COLUMNS].copy()
            csv_data = export_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Final CSV",
                data=csv_data,
                file_name="digitized_marks.csv",
                mime="text/csv",
                type="primary",
            )
