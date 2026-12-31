import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="SDI Khulsi - 1 to 36 Column Monitoring Dashboard",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title { font-size: 26px; font-weight: bold; color: #1E3A8A; margin-bottom: 4px; }
    .sub-title { font-size: 14px; color: #4B5563; margin-bottom: 18px; }
    .ai-box {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #1E3A8A;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 14px;
        line-height: 1.65;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">📊 SDI Khulsi - Full 36-Column Monitoring & Comparison Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">কলাম ১ থেকে ৩৬ পর্যন্ত প্রতিটি তথ্য (Sub-column সহ) আলাদাভাবে প্রদর্শন, Total রো, তুলনামূলক চিত্র ও AI বিশ্লেষণ।</div>',
    unsafe_allow_html=True,
)

# ১ থেকে ৩৬ নম্বর কলামের নির্দিষ্ট তালিকা (PDF-এর 0..35 ইনডেক্স অনুযায়ী)
COL_NAMES_1_TO_36 = [
    "1. SL No",
    "2. Branch Name",
    "3. MIS LAG",
    "4. AIS LAG",
    "5. Cash in Hand",
    "6. Cash at Bank",
    "7. No of Member Admission",
    "8. No of closed member",
    "9. Total Current Member",
    "10. Savings Realizable",
    "11. Savings Realized",
    "12. Savings withdraw amount",
    "13. Savings Balance",
    "14. No of Loan disbursed (borrower)",
    "15. No of loan disbursed",
    "16. Loan Disbursement",
    "17. No of fully paid loan",
    "18. Total Current Borrower",
    "19. Loan Recoverable",
    "20. Loan Collection (Regular Loan)",
    "21. Loan Collection (Loan Due)",
    "22. Loan Collection (Loan Advance)",
    "23. Loan Collection (Total)",
    "24. Periodical Due",
    "25. Current Due",
    "26. Overdue",
    "27. Total Due",
    "28. Outstanding",
    "29. Due Loan Outstanding",
    "30. No of regular paying borrower",
    "31. No of due borrower",
    "32. Borrower coverage (%)",
    "33. OTR (%)",
    "34. CRR (%)",
    "35. Portfolio at Risk (%)",
    "36. Delinquency rate (%)",
]

BRANCH_COL = "2. Branch Name"
PCT_COLS = {
    "32. Borrower coverage (%)",
    "33. OTR (%)",
    "34. CRR (%)",
    "35. Portfolio at Risk (%)",
    "36. Delinquency rate (%)",
}
RISK_COLS_BAD_IF_HIGH = {
    "24. Periodical Due",
    "25. Current Due",
    "26. Overdue",
    "27. Total Due",
    "29. Due Loan Outstanding",
    "31. No of due borrower",
    "35. Portfolio at Risk (%)",
    "36. Delinquency rate (%)",
}


def clean_num(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).replace(",", "").replace("%", "").strip()
    if s in ("", "-", "None", "nan"):
        return 0.0
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[0]) if m else 0.0


def avg_nonzero(series):
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    nz = s[s != 0]
    return float(nz.mean()) if len(nz) else 0.0


def parse_sdi_pdf_1_to_36(uploaded_file):
    """SDI PDF থেকে ঠিক ৩৬টি কলাম (১–৩৬) এবং PDF-এর মূল Total রো আলাদা করে নেয়"""
    rows = []
    report_date = "Unknown Date"
    pdf_total_row = None

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            dm = re.search(r"Reporting Date:\s*(\d{2}/\d{2}/\d{4})", text)
            if dm:
                report_date = dm.group(1)

            for tbl in page.extract_tables() or []:
                for raw_row in tbl:
                    if not raw_row or len(raw_row) < 36:
                        continue

                    cells = [
                        re.sub(r"\s+", " ", str(c or "").replace("\n", " ")).strip()
                        for c in raw_row
                    ]

                    sl = cells[0]
                    branch = cells[1]

                    # হেডার রো ও ক্রমিক নম্বর রো (1, 2, 3... 36) বাদ দেওয়া
                    if sl == "1" and branch == "2":
                        continue
                    if sl.lower() in ("sl no", "") and branch.lower() in ("branch name", ""):
                        continue

                    record = {}
                    for i, col_name in enumerate(COL_NAMES_1_TO_36):
                        if i in (0, 1):
                            record[col_name] = cells[i]
                        else:
                            record[col_name] = clean_num(cells[i])

                    if branch.lower() == "total":
                        record[BRANCH_COL] = "Total"
                        pdf_total_row = record
                    else:
                        rows.append(record)

    df = pd.DataFrame(rows)
    if df.empty:
        return None, report_date, None
    return df, report_date, pdf_total_row


def load_any_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        df, dt, pdf_total = parse_sdi_pdf_1_to_36(uploaded_file)
        return df, f"{uploaded_file.name} ({dt})", pdf_total
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file)
        return df, uploaded_file.name, None
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        return df, uploaded_file.name, None
    return None, "Unsupported", None


def append_total_row(df, label="Total", override_total=None):
    out = df.copy()
    total_row = {}
    for col in out.columns:
        if col == "1. SL No":
            total_row[col] = ""
        elif col == BRANCH_COL:
            total_row[col] = f"📌 {label}"
        elif col == "AI_Flag":
            flagged = (out[col].astype(str).str.contains("নজরদারি|⚠️")).sum()
            total_row[col] = f"{flagged} টি ফ্ল্যাগড"
        elif override_total and col in override_total:
            total_row[col] = override_total[col]
        elif pd.api.types.is_numeric_dtype(out[col]):
            if col in PCT_COLS or "(%)" in col:
                total_row[col] = round(avg_nonzero(out[col]), 2)
            else:
                total_row[col] = out[col].sum()
        else:
            total_row[col] = ""
    return pd.concat([out, pd.DataFrame([total_row])], ignore_index=True)


def run_ai_anomaly(df):
    out = df.copy()
    feats = [
        c
        for c in [
            "13. Savings Balance",
            "26. Overdue",
            "27. Total Due",
            "28. Outstanding",
            "33. OTR (%)",
            "34. CRR (%)",
            "35. Portfolio at Risk (%)",
            "36. Delinquency rate (%)",
        ]
        if c in out.columns
    ]
    if len(out) >= 3 and len(feats) >= 2:
        model = IsolationForest(contamination=0.2, random_state=42)
        preds = model.fit_predict(out[feats].fillna(0))
        out["AI_Flag"] = ["⚠️ নজরদারি প্রয়োজন" if p == -1 else "✅ স্বাভাবিক" for p in preds]
    else:
        out["AI_Flag"] = "ℹ️ পর্যাপ্ত ডেটা নেই"
    return out


def build_ai_observations(df, title, pdf_total=None):
    notes = []

    if {"10. Savings Realizable", "11. Savings Realized"}.issubset(df.columns):
        r_able = df["10. Savings Realizable"].sum()
        r_ized = df["11. Savings Realized"].sum()
        if r_able > 0:
            notes.append(f"**সঞ্চয় আদায় (কলাম ১১/১০):** ৳ {r_ized:,.0f} / ৳ {r_able:,.0f} ({(r_ized / r_able) * 100:.2f}%)।")

    if {"25. Current Due", "26. Overdue", "27. Total Due"}.issubset(df.columns):
        c_due = df["25. Current Due"].sum()
        o_due = df["26. Overdue"].sum()
        t_due = df["27. Total Due"].sum()
        notes.append(
            f"**Due বিভাজন (কলাম ২৫, ২৬, ২৭):** Current Due ৳ {c_due:,.0f} + Overdue ৳ {o_due:,.0f} = Total Due ৳ {t_due:,.0f}।"
        )

    if pdf_total:
        notes.append(
            f"**PDF Total (কলাম ৩২–৩৬):** Coverage **{pdf_total['32. Borrower coverage (%)']:.2f}%** | "
            f"OTR **{pdf_total['33. OTR (%)']:.2f}%** | CRR **{pdf_total['34. CRR (%)']:.2f}%** | "
            f"PAR **{pdf_total['35. Portfolio at Risk (%)']:.2f}%** | Delinquency **{pdf_total['36. Delinquency rate (%)']:.2f}%**।"
        )

    if BRANCH_COL in df.columns:
        for col, lbl in [
            ("26. Overdue", "Overdue (কলাম ২৬)"),
            ("35. Portfolio at Risk (%)", "PAR (কলাম ৩৫)"),
            ("36. Delinquency rate (%)", "Delinquency (কলাম ৩৬)"),
        ]:
            if col in df.columns and (df[col] != 0).any():
                top = df.loc[df[col].idxmax()]
                notes.append(f"**সর্বোচ্চ {lbl}:** **{top[BRANCH_COL]}** ({top[col]:,.2f})")

    if "AI_Flag" in df.columns:
        flagged = df[df["AI_Flag"].astype(str).str.contains("নজরদারি", na=False)]
        if not flagged.empty and BRANCH_COL in df.columns:
            names = ", ".join(flagged[BRANCH_COL].astype(str))
            notes.append(f"**AI Anomaly ({title}):** **{names}** ব্রাঞ্চ আলাদাভাবে পর্যালোচনা করুন।")

    return notes or [f"{title}-এ অতিরিক্ত কোনো অসংগতি নেই।"]


def style_pos(val):
    if isinstance(val, (int, float)):
        if val > 0:
            return "color: #065F46; background-color: #D1FAE5; font-weight: bold;"
        if val < 0:
            return "color: #991B1B; background-color: #FEE2E2; font-weight: bold;"
    return ""


def style_risk(val):
    if isinstance(val, (int, float)):
        if val < 0:
            return "color: #065F46; background-color: #D1FAE5; font-weight: bold;"
        if val > 0:
            return "color: #991B1B; background-color: #FEE2E2; font-weight: bold;"
    return ""


def render_file_section(df, label, title, pdf_total=None):
    df_ai = run_ai_anomaly(df)
    st.subheader(f"📌 {title}-এর সারসংক্ষেপ — {label}")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("13. Savings Balance", f"৳ {df_ai.get('13. Savings Balance', pd.Series([0])).sum():,.0f}")
    k2.metric("26. Overdue", f"৳ {df_ai.get('26. Overdue', pd.Series([0])).sum():,.0f}")
    k3.metric("27. Total Due", f"৳ {df_ai.get('27. Total Due', pd.Series([0])).sum():,.0f}")
    k4.metric("28. Outstanding", f"৳ {df_ai.get('28. Outstanding', pd.Series([0])).sum():,.0f}")
    k5.metric("33. OTR (%)", f"{(pdf_total['33. OTR (%)'] if pdf_total else avg_nonzero(df_ai.get('33. OTR (%)', pd.Series([0])))):.2f}%")
    k6.metric("35. PAR (%)", f"{(pdf_total['35. Portfolio at Risk (%)'] if pdf_total else avg_nonzero(df_ai.get('35. Portfolio at Risk (%)', pd.Series([0])))):.2f}%")

    tbl = append_total_row(df_ai, label=f"{title} Total", override_total=pdf_total)
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    st.download_button(
        label=f"⬇️ {title} (কলাম ১–৩৬) CSV ডাউনলোড",
        data=tbl.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{title}_1_to_36.csv",
        mime="text/csv",
        key=f"dl_{title}",
    )

    obs_html = "<br>".join([f"• {x}" for x in build_ai_observations(df_ai, title, pdf_total)])
    st.markdown(
        f'<div class="ai-box"><b>🤖 AI বিস্তারিত অবজারভেশন — {title}</b><br>{obs_html}</div>',
        unsafe_allow_html=True,
    )
    return df_ai


# ------------------------------------------------------------------
# সাইডবার ও ডুয়াল ফাইল ফ্লো
# ------------------------------------------------------------------
st.sidebar.header("📂 দুটি ফাইল আপলোড করুন")
f1 = st.sidebar.file_uploader("ফাইল ১ (বেস / পূর্ববর্তী)", type=["pdf", "xlsx", "csv"], key="f1")
f2 = st.sidebar.file_uploader("ফাইল ২ (তুলনামূলক / বর্তমান)", type=["pdf", "xlsx", "csv"], key="f2")

df1 = df2 = None
lbl1 = lbl2 = ""
tot1 = tot2 = None

if f1 is not None:
    d1, lbl1, tot1 = load_any_file(f1)
    if d1 is not None and not d1.empty:
        df1 = render_file_section(d1, lbl1, "ফাইল ১", tot1)
    else:
        st.error("ফাইল ১ থেকে ৩৬-কলাম ডেটা পড়া যায়নি।")

if f2 is not None:
    st.markdown("---")
    d2, lbl2, tot2 = load_any_file(f2)
    if d2 is not None and not d2.empty:
        df2 = render_file_section(d2, lbl2, "ফাইল ২", tot2)
    else:
        st.error("ফাইল ২ থেকে ৩৬-কলাম ডেটা পড়া যায়নি।")

if df1 is not None and df2 is not None and BRANCH_COL in df1.columns and BRANCH_COL in df2.columns:
    st.markdown("---")
    st.subheader(f"⚖️ তুলনামূলক চিত্র (কলাম ৩–৩৬): {lbl1} বনাম {lbl2}")

    numeric_comp = [c for c in COL_NAMES_1_TO_36[2:] if c in df1.columns and c in df2.columns]
    merged = pd.merge(
        df1[[BRANCH_COL] + numeric_comp],
        df2[[BRANCH_COL] + numeric_comp],
        on=BRANCH_COL,
        suffixes=("_F1", "_F2"),
        how="outer",
    ).fillna(0)

    diff = pd.DataFrame({BRANCH_COL: merged[BRANCH_COL]})
    pos_cols, risk_cols = [], []
    for c in numeric_comp:
        dcol = f"{c} (Diff)"
        diff[dcol] = merged[f"{c}_F2"] - merged[f"{c}_F1"]
        if c in RISK_COLS_BAD_IF_HIGH:
            risk_cols.append(dcol)
        else:
            pos_cols.append(dcol)

    diff_total = append_total_row(diff, label="Net Total Diff")
    styled = diff_total.style.format(precision=2)
    if pos_cols:
        styled = styled.map(style_pos, subset=pos_cols)
    if risk_cols:
        styled = styled.map(style_risk, subset=risk_cols)

    st.dataframe(styled, use_container_width=True, hide_index=True)

elif f1 is None and f2 is None:
    st.info("বাম পাশের সাইডবার থেকে ফাইল ১ এবং ফাইল ২ আপলোড করুন।")
