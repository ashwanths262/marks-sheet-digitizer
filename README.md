# Lab & Quiz Marks Sheet Digitizer

## Overview
The **Lab & Quiz Marks Sheet Digitizer** is a Streamlit web application that digitizes photographed or scanned marks sheets (images and multi-page PDFs) into validated records (`roll_no`, `name`, `marks`) with live editing, rule/roster validation, per-session draft recovery, and CSV/Excel export.

**Live Demo:** [https://marks-sheet-digitizer-iuu6538vhzkaakxqrebpgi.streamlit.app](https://marks-sheet-digitizer-iuu6538vhzkaakxqrebpgi.streamlit.app)

---

## Extraction Modes
- **Local Offline OCR (`RapidOCR` + `onnxruntime`):** Runs locally without an API key or external cloud upload. Uses optional grayscale contrast boosting, `1280px` image scaling, `1.35` PDF render scale, adaptive row height grouping, and sequential execution.
- **Cloud Gemini Vision (`google-genai`):** Uses `gemini-3.8-flash` with fallback to `gemini-3.5-flash-lite`, up to `2200px` image scaling, bounded batch concurrency, and configurable horizontal column masking (`Mask Start %` / `Mask End %`).

---

## Key Features
- **Batch Image & PDF Processing:** Supports `JPG`, `JPEG`, `PNG`, and multi-page `PDF` files with configurable per-PDF page caps, manual rotation, auto-deskewing, and toggleable UI previews.
- **Live Validation & Roster Matching:** Flags missing roll numbers or names, duplicate roll numbers, suspicious text/formats, absent markers (`AB`, `ABSENT`, `NA`, `-`), non-numeric marks, out-of-range scores, and mismatches against an optional master roster CSV (plus auto-fills missing names when a `name` column is present in the roster).
- **Per-Session Draft Recovery:** Saves session drafts under `.marks_drafts/` so accidental refreshes can recover working rows without colliding across sessions.
- **Interactive Editor & Export:** Edit rows inline in `st.data_editor` and download `digitized_marks.csv` or `digitized_marks.xlsx`.

---

## Local Setup & Run
```bash
git clone [https://github.com/ashwanths262/marks-sheet-digitizer.git](https://github.com/ashwanths262/marks-sheet-digitizer.git)
cd marks-sheet-digitizer
python -m pip install -r requirements.txt
python -m streamlit run app.py
