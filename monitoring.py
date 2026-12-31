import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from sklearn.ensemble import IsolationForest

RISK_TARGETS = [
    "Borrower Coverage (%)",
    "OTR (%)",
    "CRR (%)",
    "Portfolio at Risk (%)",
    "Delinquency Rate (%)",
]


def _clean_num(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).replace(",", "").replace("%", "").strip()
    if s in ("", "-", "None"):
        return 0.0
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(nums[0]) if nums else 0.0


def _build_column_bands(page):
    """
    হেডারের শব্দগুলো থেকে কলামের সীমানা (x_start, x_end, label) তৈরি করে।
    যেমন: Borrower coverage, OTR, CRR, Portfolio at Risk, Delinquency
    """
    words = page.extract_words(keep_blank_chars=False)
    if not words:
        return []

    header_specs = [
        ("Borrower Coverage (%)", ["borrower", "coverage"]),
        ("OTR (%)", ["otr"]),
        ("CRR (%)", ["crr"]),
        ("Portfolio at Risk (%)", ["portfolio", "risk"]),
        ("Delinquency Rate (%)", ["delinquency"]),
    ]

    anchors = []
    for target_col, keys in header_specs:
        matched = [
            w for w in words
            if w["top"] < 220 and any(k in w["text"].lower() for k in keys)
        ]
        if matched:
            x_min = min(w["x0"] for w in matched)
            x_max = max(w["x1"] for w in matched)
            anchors.append((x_min, x_max, target_col))

    anchors.sort(key=lambda t: t[0])

    # প্রতিটি কলামের জন্য পাশের কলামের মাঝামাঝি বাউন্ডারি নির্ধারণ
    bands = []
    for i, (x_min, x_max, col_name) in enumerate(anchors):
        left = (anchors[i - 1][1] + x_min) / 2.0 if i > 0 else x_min - 25
        right = (x_max + anchors[i + 1][0]) / 2.0 if i + 1 < len(anchors) else x_max + 35
        bands.append((left, right, col_name))
    return bands


def parse_pdf_columnwise(uploaded_file):
    """কলামের সীমানা ও টেবিল কলাম ধরে PDF থেকে ডেটা বের করে"""
    rows = []
    report_date = "Unknown Date"

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            full_text = page.extract_text() or ""
            dm = re.search(r"Reporting Date:\s*(\d{2}/\d{2}/\d{4})", full_text)
            if dm:
                report_date = dm.group(1)

            bands = _build_column_bands(page)
            words = page.extract_words(keep_blank_chars=False)

            # টেবিলের প্রতিটি রো-এর কলাম ধরে পড়া
            tables = page.extract_tables() or []
            for tbl in tables:
                for r in tbl:
                    if not r or len(r) < 5:
                        continue
                    branch = re.sub(r"\s+", " ", str(r[0] or "").replace("\n", " ")).strip()
                    if not branch or any(k in branch for k in ["MIS", "Branch", "Name", "4", "Total"]):
                        continue

                    row_dict = {
                        "Branch": branch,
                        "Cash in Hand": _clean_num(r[2] if len(r) > 2 else 0),
                        "Cash at Bank": _clean_num(r[3] if len(r) > 3 else 0),
                        "Total Member": _clean_num(r[6] if len(r) > 6 else 0),
                        "Savings Realizable": _clean_num(r[7] if len(r) > 7 else 0),
                        "Savings Realized": _clean_num(r[8] if len(r) > 8 else 0),
                        "Savings Balance": _clean_num(r[10] if len(r) > 10 else 0),
                        "Loan Disbursed": _clean_num(r[12] if len(r) > 12 else 0),
                        "Total Due": _clean_num(r[23] if len(r) > 23 else 0),
                        "Loan Outstanding": _clean_num(r[24] if len(r) > 24 else 0),
                    }

                    # কলাম-ব্যান্ড অনুযায়ী শেষের শতাংশ কলামগুলো আলাদাভাবে ধরা
                    for col in RISK_TARGETS:
                        row_dict[col] = 0.0

                    first_word = branch.split()[0].lower()
                    b_words = [w for w in words if first_word in w["text"].lower() and w["x0"] < 140]
                    if b_words and bands:
                        y0 = b_words[0]["top"] - 6
                        y1 = y0 + 28
                        for left, right, col_name in bands:
                            cell_nums = [
                                _clean_num(w["text"])
                                for w in words
                                if y0 <= w["top"] <= y1
                                and left <= ((w["x0"] + w["x1"]) / 2.0) <= right
                                and re.fullmatch(r"\d+(?:\.\d+)?", w["text"].strip())
                            ]
                            if cell_nums:
                                row_dict[col_name] = cell_nums[-1]

                    rows.append(row_dict)

    return pd.DataFrame(rows), report_date


def apply_column_mapping(df, mapping: dict):
    """ইউজার বা অটো-ম্যাপ অনুযায়ী কলামগুলোকে স্ট্যান্ডার্ড কলামে রূপান্তর করে"""
    out = df.copy()
    for target_col, src_col in mapping.items():
        if src_col and src_col != "-- None --" and src_col in out.columns:
            out[target_col] = out[src_col].apply(_clean_num)
        elif target_col not in out.columns:
            out[target_col] = 0.0
    return out


def auto_guess_mapping(columns):
    guess = {}
    cols = list(columns)
    patterns = {
        "Borrower Coverage (%)": ["coverage", "borrower"],
        "OTR (%)": ["otr"],
        "CRR (%)": ["crr"],
        "Portfolio at Risk (%)": ["portfolio", "par"],
        "Delinquency Rate (%)": ["delinquency"],
    }
    for target, keys in patterns.items():
        found = "-- None --"
        for c in cols:
            cl = str(c).lower()
            if any(k in cl for k in keys):
                found = c
                break
        guess[target] = found
    return guess
