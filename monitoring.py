import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="SDI Khulsi - Column-wise Monitoring Dashboard",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title { font-size: 28px; font-weight: bold; color: #1E3A8A; margin-bottom: 4px; }
    .sub-title { font-size: 15px; color: #4B5563; margin-bottom: 18px; }
    .ai-box {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #1E3A8A;
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 14px;
        line-height: 1.65;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">📊 SDI Khulsi - Daily Summary, Comparison & AI Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">PDF, Excel ও CSV আপলোড করে Borrower Coverage, OTR, CRR, Portfolio at Risk ও Delinquency Rate-সহ সারসংক্ষেপ ও তুলনা দেখুন।</div>',
    unsafe_allow_html=True,
)

RISK_COLS = [
    "Borrower Coverage (%)",
    "OTR (%)",
    "CRR (%)",
    "Portfolio at Risk (%)",
    "Delinquency Rate (%)",
]
CORE_RISK_COLS = [
    "OTR (%)",
    "CRR (%)",
    "Portfolio at Risk (%)",
    "Delinquency Rate (%)",
]
PCT_COLS = set(RISK_COLS)


# ------------------------------------------------------------------
# ১. হেল্পার ফাংশন ও ফাইল পার্সিং
# ------------------------------------------------------------------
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


def parse_pdf_columnwise(uploaded_file):
    """
    SDI Periodical Monitoring Report PDF থেকে প্রতিটি রো-এর
    শেষের ৫টি শতাংশ কলাম ডান থেকে বাম দিকে (Right-to-Left) ম্যাপ করে।
    ক্রম: [Borrower Coverage, OTR, CRR, Portfolio at Risk, Delinquency Rate]
    """
    rows = []
    report_date = "Unknown Date"

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            dm = re.search(r"Reporting Date:\s*(\d{2}/\d{2}/\d{4})", text)
            if dm:
                report_date = dm.group(1)

            tables = page.extract_tables() or []
            for tbl in tables:
                for raw_row in tbl:
                    if not raw_row or len(raw_row) < 10:
                        continue

                    cells = [
                        re.sub(r"\s+", " ", str(c or "").replace("\n", " ")).strip()
                        for c in raw_row
                    ]
                    branch = cells[0]

                    if not branch or branch in ("4", "10", "12") or any(
                        k in branch.lower()
                        for k in ["mis", "branch", "name", "total", "signature"]
                    ):
                        continue

                    # ডান দিকের শেষ ৭টি সেল থেকে দশমিক সংখ্যা সংগ্রহ
                    tail_decimals = []
                    for c in reversed(cells[-7:]):
                        found = re.findall(r"\d+\.\d+", c)
                        for val in reversed(found):
                            tail_decimals.append(float(val))
                        if len(tail_decimals) >= 5:
                            break
                    tail_decimals.reverse()

                    cov = otr = crr = par = delinq = 0.0
                    if len(tail_decimals) == 5:
                        cov, otr, crr, par, delinq = tail_decimals
                    elif len(tail_decimals) == 4:
                        cov, otr, par, delinq = tail_decimals
                    elif len(tail_decimals) == 3:
                        otr, crr, par = tail_decimals

                    def g(idx):
                        return clean_num(cells[idx]) if idx < len(cells) else 0.0

                    rows.append(
                        {
                            "Branch": branch,
                            "Cash in Hand": g(2),
                            "Cash at Bank": g(3),
                            "Total Member": g(6),
                            "Savings Realizable": g(7),
                            "Savings Realized": g(8),
                            "Savings Withdraw": g(9),
                            "Savings Balance": g(10),
                            "Loan Disbursed": g(12),
                            "Total Due": g(23),
                            "Loan Outstanding": g(24),
                            "Borrower Coverage (%)": cov,
                            "OTR (%)": otr,
                            "CRR (%)": crr,
                            "Portfolio at Risk (%)": par,
                            "Delinquency Rate (%)": delinq,
                        }
                    )

    df = pd.DataFrame(rows)
    return (None if df.empty else df), report_date


def auto_guess_mapping(columns):
    cols = list(columns)
    patterns = {
        "Borrower Coverage (%)": ["coverage", "borrower"],
        "OTR (%)": ["otr"],
        "CRR (%)": ["crr"],
        "Portfolio at Risk (%)": ["portfolio", "par", "risk"],
        "Delinquency Rate (%)": ["delinquency"],
    }
    guess = {}
    for target, keys in patterns.items():
        found = "-- None --"
        for c in cols:
            if any(k in str(c).lower() for k in keys):
                found = c
                break
        guess[target] = found
    return guess


def apply_column_mapping(df, mapping):
    out = df.copy()
    if "Branch" not in out.columns and len(out.columns) > 0:
        out = out.rename(columns={out.columns[0]: "Branch"})

    for target_col, src_col in mapping.items():
        if src_col and src_col != "-- None --" and src_col in out.columns:
            out[target_col] = out[src_col].apply(clean_num)
        elif target_col not in out.columns:
            out[target_col] = 0.0
    return out


def load_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        df, dt = parse_pdf_columnwise(uploaded_file)
        return df, f"{uploaded_file.name} ({dt})"
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file), uploaded_file.name
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file), uploaded_file.name
    return None, "Unsupported"


# ------------------------------------------------------------------
# ২. Total রো, AI বিশ্লেষণ ও কন্ডিশনাল ফরম্যাটিং
# ------------------------------------------------------------------
def append_total_row(df, label="Total"):
    out = df.copy()
    total_row = {}
    for col in out.columns:
        if col == "Branch":
            total_row[col] = f"📌 {label}"
        elif col == "AI_Flag":
            flagged = (out[col].astype(str).str.contains("নজরদারি|⚠️")).sum()
            total_row[col] = f"{flagged} টি ফ্ল্যাগড"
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
        for c in ["Savings Balance", "Loan Outstanding", "Total Due"] + CORE_RISK_COLS
        if c in out.columns
    ]
    if len(out) >= 3 and len(feats) >= 2:
        model = IsolationForest(contamination=0.2, random_state=42)
        preds = model.fit_predict(out[feats].fillna(0))
        out["AI_Flag"] = ["⚠️ নজরদারি প্রয়োজন" if p == -1 else "✅ স্বাভাবিক" for p in preds]
    else:
        out["AI_Flag"] = "ℹ️ পর্যাপ্ত ডেটা নেই"
    return out


def build_ai_observations(df, title):
    notes = []

    if {"Savings Realizable", "Savings Realized"}.issubset(df.columns):
        realizable = df["Savings Realizable"].sum()
        realized = df["Savings Realized"].sum()
        if realizable > 0:
            rate = (realized / realizable) * 100
            notes.append(
                f"**সঞ্চয় আদায়ের হার:** ৳ {realized:,.0f} / ৳ {realizable:,.0f} ({rate:.2f}%)।"
            )

    if {"Cash in Hand", "Cash at Bank", "Savings Balance"}.issubset(df.columns):
        cash = df["Cash in Hand"].sum() + df["Cash at Bank"].sum()
        sav = df["Savings Balance"].sum()
        if sav > 0:
            notes.append(
                f"**তারল্য অনুপাত:** মোট ক্যাশ ৳ {cash:,.0f} (সঞ্চয়ের {(cash / sav) * 100:.2f}%)।"
            )

    for col, lbl in [
        ("OTR (%)", "OTR"),
        ("CRR (%)", "CRR"),
        ("Portfolio at Risk (%)", "Portfolio at Risk"),
        ("Delinquency Rate (%)", "Delinquency Rate"),
    ]:
        if col in df.columns and "Branch" in df.columns and (df[col] != 0).any():
            top = df.loc[df[col].idxmax()]
            notes.append(
                f"**{lbl}:** গড় **{avg_nonzero(df[col]):.2f}%** | সর্বোচ্চ **{top['Branch']}** ({top[col]:.2f}%)।"
            )

    if {"Branch", "Loan Outstanding"}.issubset(df.columns):
        zero_mem = df[(df.get("Total Member", 1) == 0) & (df["Loan Outstanding"] > 0)]
        if not zero_mem.empty:
            names = ", ".join(zero_mem["Branch"].astype(str))
            notes.append(
                f"**ডেটা অসংগতি:** {names} ব্রাঞ্চে সদস্য সংখ্যা ০ থাকলেও Loan Outstanding আছে।"
            )

    if "AI_Flag" in df.columns:
        flagged = df[df["AI_Flag"].astype(str).str.contains("নজরদারি", na=False)]
        if not flagged.empty:
            names = ", ".join(flagged["Branch"].astype(str))
            notes.append(
                f"**AI Anomaly ({title}):** **{names}** ব্রাঞ্চের পোর্টফোলিও প্যাটার্ন গড় থেকে আলাদা—যাচাই করুন।"
            )

    return notes or [f"{title}-এ অতিরিক্ত কোনো অসংগতি পাওয়া যায়নি।"]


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


def render_mapping_ui(df, title, key_prefix):
    guess = auto_guess_mapping(df.columns)
    options = ["-- None --"] + list(df.columns)
    mapping = {}
    with st.expander(f"🧭 {title} — কলাম ম্যাপিং (প্রয়োজনে বদলান)"):
        cols = st.columns(len(RISK_COLS))
        for i, target in enumerate(RISK_COLS):
            default_val = guess.get(target, "-- None --")
            idx = options.index(default_val) if default_val in options else 0
            mapping[target] = cols[i].selectbox(
                target, options, index=idx, key=f"{key_prefix}_{target}"
            )
    return apply_column_mapping(df, mapping)


def render_summary(df, label, title):
    df_ai = run_ai_anomaly(df)
    st.subheader(f"📌 {title}-এর সারসংক্ষেপ — {label}")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("মোট সঞ্চয়", f"৳ {df_ai.get('Savings Balance', pd.Series([0])).sum():,.0f}")
    k2.metric("মোট ঋণ স্থিতি", f"৳ {df_ai.get('Loan Outstanding', pd.Series([0])).sum():,.0f}")
    k3.metric("গড় OTR (%)", f"{avg_nonzero(df_ai['OTR (%)']):.2f}%")
    k4.metric("গড় CRR (%)", f"{avg_nonzero(df_ai['CRR (%)']):.2f}%")
    k5.metric("গড় PAR (%)", f"{avg_nonzero(df_ai['Portfolio at Risk (%)']):.2f}%")
    k6.metric("গড় Delinquency (%)", f"{avg_nonzero(df_ai['Delinquency Rate (%)']):.2f}%")

    tbl = append_total_row(df_ai, label=f"{title} Total")
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    st.download_button(
        label=f"⬇️ {title} সারসংক্ষেপ (CSV)",
        data=tbl.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{title}_summary.csv",
        mime="text/csv",
        key=f"dl_{title}",
    )

    obs_html = "<br>".join([f"• {x}" for x in build_ai_observations(df_ai, title)])
    st.markdown(
        f'<div class="ai-box"><b>🤖 AI বিস্তারিত অবজারভেশন — {title}</b><br>{obs_html}</div>',
        unsafe_allow_html=True,
    )
    return df_ai


# ------------------------------------------------------------------
# ৩. সাইডবার ও মূল ড্যাশবোর্ড ফ্লো
# ------------------------------------------------------------------
st.sidebar.header("📂 দুটি ফাইল আপলোড করুন")
f1 = st.sidebar.file_uploader("ফাইল ১ (বেস / পূর্ববর্তী)", type=["pdf", "xlsx", "csv"], key="f1")
f2 = st.sidebar.file_uploader("ফাইল ২ (তুলনামূলক / বর্তমান)", type=["pdf", "xlsx", "csv"], key="f2")

df1_final = df2_final = None
lbl1 = lbl2 = ""

if f1 is not None:
    raw1, lbl1 = load_file(f1)
    if raw1 is not None and not raw1.empty:
        mapped1 = render_mapping_ui(raw1, "ফাইল ১", "m1")
        df1_final = render_summary(mapped1, lbl1, "ফাইল ১")
    else:
        st.error("ফাইল ১ থেকে ডেটা পড়া যায়নি।")

if f2 is not None:
    st.markdown("---")
    raw2, lbl2 = load_file(f2)
    if raw2 is not None and not raw2.empty:
        mapped2 = render_mapping_ui(raw2, "ফাইল ২", "m2")
        df2_final = render_summary(mapped2, lbl2, "ফাইল ২")
    else:
        st.error("ফাইল ২ থেকে ডেটা পড়া যায়নি।")

if df1_final is not None and df2_final is not None:
    st.markdown("---")
    st.subheader(f"⚖️ তুলনামূলক চিত্র: {lbl1} বনাম {lbl2}")

    comp_cols = ["Savings Balance", "Loan Outstanding", "Total Due"] + CORE_RISK_COLS
    avail_cols = [c for c in comp_cols if c in df1_final.columns and c in df2_final.columns]

    merged = pd.merge(
        df1_final[["Branch"] + avail_cols],
        df2_final[["Branch"] + avail_cols],
        on="Branch",
        suffixes=("_F1", "_F2"),
        how="outer",
    ).fillna(0)

    diff = pd.DataFrame({"Branch": merged["Branch"]})
    pos_cols, risk_cols = [], []

    for c in avail_cols:
        dcol = f"{c} (পরিবর্তন)"
        diff[dcol] = merged[f"{c}_F2"] - merged[f"{c}_F1"]
        if c in ("Portfolio at Risk (%)", "Delinquency Rate (%)", "Total Due"):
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

    same_check = all(abs(diff[f"{c} (পরিবর্তন)"].sum()) < 1e-6 for c in avail_cols)
    if same_check:
        st.warning(
            "ফাইল ১ ও ফাইল ২-এর নির্বাচিত কলামগুলোতে কোনো পরিবর্তন পাওয়া যায়নি (উভয় রিপোর্ট সম্ভবত একই তারিখের বা অভিন্ন)।"
        )

elif f1 is None and f2 is None:
    st.info("বাম পাশের সাইডবার থেকে ফাইল ১ এবং ফাইল ২ আপলোড করুন।")
