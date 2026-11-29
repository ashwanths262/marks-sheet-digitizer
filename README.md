# Lab & Quiz Marks Sheet Digitizer

## Overview
The **Lab & Quiz Marks Sheet Digitizer** is an AI-powered software utility designed to automate the digitization of tabular student assessment records from scanned or photographed marks sheets. By leveraging multimodal vision-language models and live human-in-the-loop validation, the system eliminates manual data entry bottlenecks, flags anomalies, and exports clean spreadsheet-ready CSV files.

**Live Demo:** [https://marks-sheet-digitizer-iuu6538vhzkaakxqrebpgi.streamlit.app](https://marks-sheet-digitizer-iuu6538vhzkaakxqrebpgi.streamlit.app)

---

## Key Features
- **Batch Image & Multi-Page PDF Support:** Accepts multiple `JPG`, `JPEG`, `PNG`, and `PDF` files in a single batch and processes pages concurrently.
- **Multimodal Tabular Extraction:** Extracts `roll_no`, `name`, and `marks` directly from handwritten or printed sheets using Google Gemini Vision (`gemini-3.8-flash` with automatic fallback to `gemini-3.5-flash-lite`).
- **Live Rule-Based Validation:**
  - **Range Checks:** Flags marks below `Minimum Marks` or above `Maximum Marks`.
  - **Duplicate Detection:** Highlights repeated roll numbers across all uploaded pages.
  - **Completeness & Format Checks:** Flags missing roll numbers, missing names, non-numeric entries, and absent markers (`AB`, `NA`, `-`).
  - **Source Page Traceability:** Tags every warning with the exact source filename and page number.
- **Interactive Human-in-the-Loop Table (`st.data_editor`):** Edit cells, add missing rows, or delete false rows inline with real-time validation updates before exporting.
- **Clean 3-Column CSV Export:** Downloads verified records (`roll_no`, `name`, `marks`) as `digitized_marks.csv`.

---

## Project Structure
```text
marks-sheet-digitizer/
├── app.py              # Main Streamlit application, PDF/image preprocessing, AI extraction, live validation & CSV export
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
