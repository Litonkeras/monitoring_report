import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="SDI Khulsi - Dual Summary & AI Dashboard",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title { font-size: 28px; font-weight: bold; color: #1E3A8A; margin-bottom: 4px; }
    .sub-title { font-size: 15px; color: #4B5563; margin-bottom: 18px; }
    .ai-box { background-color: #F8FAFC; border: 1px solid #CBD5E1; border-left: 5px solid #1E3A8A; padding: 16px; border-radius: 8px; margin-bottom: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">📊 SDI Khulsi - Daily Summary, Comparison & AI Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">১ম ও ২য় উভয় ফাইলের সারসংক্ষেপ (Total রোসহ), তুলনামূলক পার্থক্য এবং AI বিস্তারিত অবজারভেশন।</div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# ১. ফাইল পার্সিং ও ক্লিনিং
# ------------------------------------------------------------------
NUMERIC_COLS = [
    "Cash in Hand",
    "Cash at Bank",
    "Total Member",
    "Savings Realizable",
    "Savings Realized",
    "Savings Withdraw",
    "Savings Balance",
    "Loan Disbursed",
    "Total Borrower",
    "Loan Collection",
    "Total Due",
    "Loan Outstanding",
    "Due Loan Outstanding",
    "Borrower Coverage (%)",
    "OTR (%)",
    "PAR (%)",
    "Delinquency (%)",
]

PCT_COLS = {"Borrower Coverage (%)", "OTR (%)", "PAR (%)", "Delinquency (%)"}


def clean_number(val):
    if pd.isna(val) or val is None:
        return 0.0
    s = str(val).replace(",", "").replace(" ", "").strip()
    if s in ("", "-"):
        return 0.0
    match = re.findall(r"-?\d+\.?\d*", s)
    if match:
        try:
            return float(match[0])
        except ValueError:
            return 0.0
    return 0.0


def parse_sdi_pdf(file):
    rows = []
    report_date = "Unknown Date"

    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            date_match = re.search(r"Reporting Date:\s*(\d{2}/\d{2}/\d{4})", text)
            if date_match:
                report_date = date_match.group(1)

            for table in page.extract_tables() or []:
                for row in table:
                    if not row or len(row) < 10:
                        continue
                    first_cell = str(row[0] or "").replace("\n", " ").strip()
                    if not first_cell or any(k in first_cell for k in ["MIS", "Branch", "Name", "4", "Total"]):
                        continue

                    branch_name = re.sub(r"\s+", " ", first_cell)

                    def get_val(idx):
                        return clean_number(row[idx]) if idx < len(row) else 0.0

                    rows.append(
                        {
                            "Branch": branch_name,
                            "Cash in Hand": get_val(2),
                            "Cash at Bank": get_val(3),
                            "Total Member": get_val(6),
                            "Savings Realizable": get_val(7),
                            "Savings Realized": get_val(8),
                            "Savings Withdraw": get_val(9),
                            "Savings Balance": get_val(10),
                            "Loan Disbursed": get_val(12),
                            "Total Borrower": get_val(14),
                            "Loan Collection": get_val(19),
                            "Total Due": get_val(23),
                            "Loan Outstanding": get_val(24),
                            "Due Loan Outstanding": get_val(25),
                            "Borrower Coverage (%)": get_val(28),
                            "OTR (%)": get_val(29),
                            "PAR (%)": get_val(30),
                            "Delinquency (%)": get_val(31),
                        }
                    )

    df = pd.DataFrame(rows)
    if df.empty:
        return None, report_date
    return df, report_date


def load_any_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return parse_sdi_pdf(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file), uploaded_file.name
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file), uploaded_file.name
    return None, "Unsupported"


def append_total_row(df, label="Total"):
    """টেবিলের নিচে Total রো যুক্ত করে (সংখ্যার যোগফল, শতাংশের গড়)"""
    out = df.copy()
    total_row = {}
    for col in out.columns:
        if col == "Branch":
            total_row[col] = f"📌 {label}"
        elif col == "AI_Flag":
            flagged = (out[col].astype(str).str.contains("নজরদারি|ঝুঁকি|⚠️")).sum()
            total_row[col] = f"{flagged} টি ফ্ল্যাগড"
        elif pd.api.types.is_numeric_dtype(out[col]):
            if col in PCT_COLS or "(%)" in col:
                non_zero = out[col][out[col] != 0]
                total_row[col] = round(non_zero.mean(), 2) if len(non_zero) else 0.0
            else:
                total_row[col] = out[col].sum()
        else:
            total_row[col] = ""
    return pd.concat([out, pd.DataFrame([total_row])], ignore_index=True)


# ------------------------------------------------------------------
# ২. AI অ্যানোমালি ডিটেকশন ও বিস্তারিত অবজারভেশন
# ------------------------------------------------------------------
def run_ai_anomaly(df):
    out = df.copy()
    features = [c for c in ["Savings Balance", "Loan Outstanding", "Total Due", "PAR (%)"] if c in out.columns]
    if len(out) >= 3 and len(features) >= 2:
        X = out[features].fillna(0)
        model = IsolationForest(contamination=0.2, random_state=42)
        preds = model.fit_predict(X)
        out["AI_Flag"] = ["⚠️ নজরদারি প্রয়োজন" if p == -1 else "✅ স্বাভাবিক" for p in preds]
    else:
        out["AI_Flag"] = "ℹ️ পর্যাপ্ত ডেটা নেই"
    return out


def build_detailed_ai_observations(df, label):
    """ফাইলের ভেতরের সব ধরনের লুকানো তথ্য ও ঝুঁকি AI নিয়ম + পরিসংখ্যান দিয়ে ব্যাখ্যা করে"""
    notes = []

    # ১. সঞ্চয় আদায় বনাম লক্ষ্যমাত্রা
    if {"Savings Realizable", "Savings Realized"}.issubset(df.columns):
        realizable = df["Savings Realizable"].sum()
        realized = df["Savings Realized"].sum()
        if realizable > 0:
            ratio = (realized / realizable) * 100
            notes.append(
                f"**সঞ্চয় আদায়ের হার:** মোট আদায়যোগ্য সঞ্চয় ৳ {realizable:,.0f}-এর বিপরীতে আদায় হয়েছে ৳ {realized:,.0f} ({ratio:.2f}%)। "
                + ("লক্ষ্যমাত্রার চেয়ে বেশি আদায় হয়েছে।" if ratio >= 100 else "লক্ষ্যমাত্রার নিচে আদায় হয়েছে, যা পর্যালোচনা দরকার।")
            )

    # ২. তারল্য ও ক্যাশ পজিশন
    if {"Cash in Hand", "Cash at Bank", "Savings Balance"}.issubset(df.columns):
        cash_total = df["Cash in Hand"].sum() + df["Cash at Bank"].sum()
        sav_total = df["Savings Balance"].sum()
        if sav_total > 0:
            liq = (cash_total / sav_total) * 100
            notes.append(
                f"**তারল্য (Liquidity) অনুপাত:** মোট ক্যাশ (হাতে + ব্যাংকে) ৳ {cash_total:,.0f}, যা মোট সঞ্চয়ের {liq:.2f}%।"
            )

    # ৩. ঋণ ঝুঁকি ও বকেয়া ঘনত্ব
    if {"Total Due", "Loan Outstanding"}.issubset(df.columns):
        due = df["Total Due"].sum()
        out_loan = df["Loan Outstanding"].sum()
        if out_loan > 0:
            due_ratio = (due / out_loan) * 100
            notes.append(
                f"**বকেয়া ঘনত্ব:** মোট ঋণ স্থিতি ৳ {out_loan:,.0f}-এর মধ্যে মোট বকেয়া ৳ {due:,.0f} ({due_ratio:.2f}%)।"
            )

    # ৪. ব্রাঞ্চভিত্তিক চরম মান (Highest / Lowest)
    if "Branch" in df.columns:
        if "PAR (%)" in df.columns and df["PAR (%)"].max() > 0:
            top_par = df.loc[df["PAR (%)"].idxmax()]
            notes.append(
                f"**সর্বোচ্চ PAR ঝুঁকি:** **{top_par['Branch']}** ব্রাঞ্চে PAR সবচেয়ে বেশি ({top_par['PAR (%)']:.2f}%)।"
            )
        if "Savings Balance" in df.columns and df["Savings Balance"].max() > 0:
            top_sav = df.loc[df["Savings Balance"].idxmax()]
            notes.append(
                f"**সর্ববৃহৎ সঞ্চয় পোর্টফোলিও:** **{top_sav['Branch']}** ব্রাঞ্চের সঞ্চয় স্থিতি সর্বোচ্চ (৳ {top_sav['Savings Balance']:,.0f})।"
            )

    # ৫. ডেটা কোয়ালিটি / অসংগতি চেক (যেমন: শূন্য মেম্বার কিন্তু বড় লোন বা ব্যাংক ব্যালেন্স)
    if {"Branch", "Loan Outstanding"}.issubset(df.columns):
        zero_member_loans = df[(df.get("Total Member", 1) == 0) & (df["Loan Outstanding"] > 0)]
        if not zero_member_loans.empty:
            names = ", ".join(zero_member_loans["Branch"].astype(str).tolist())
            notes.append(
                f"**ডেটা অসংগতি (Data Quality Alert):** {names} — এখানে সদস্য সংখ্যা ০ বা অনুপস্থিত থাকা সত্ত্বেও ঋণ স্থিতি (Loan Outstanding) দেখা যাচ্ছে। PDF/MIS এক্সপোর্টে কলাম অ্যালাইনমেন্ট বা এন্ট্রি যাচাই করুন।"
            )

    # ৬. Isolation Forest ফ্ল্যাগড ব্রাঞ্চ
    if "AI_Flag" in df.columns:
        flagged_df = df[df["AI_Flag"].str.contains("নজরদারি", na=False)]
        if not flagged_df.empty:
            names = ", ".join(flagged_df["Branch"].astype(str).tolist())
            notes.append(
                f"**AI Anomaly Detection:** অ্যালগরিদম অনুযায়ী **{names}** ব্রাঞ্চের প্যারামিটারগুলো গড় প্যাটার্ন থেকে আলাদা—এগুলোর অডিট/ভিজিট অগ্রাধিকার দিন।"
            )

    if not notes:
        notes.append(f"{label}-এ অতিরিক্ত কোনো অস্বাভাবিক প্যাটার্ন পাওয়া যায়নি।")
    return notes


# ------------------------------------------------------------------
# ৩. কন্ডিশনাল ফরম্যাটিং
# ------------------------------------------------------------------
def style_positive_variance(val):
    if isinstance(val, (int, float)):
        if val > 0:
            return "color: #065F46; background-color: #D1FAE5; font-weight: bold;"
        if val < 0:
            return "color: #991B1B; background-color: #FEE2E2; font-weight: bold;"
    return ""


def style_risk_variance(val):
    if isinstance(val, (int, float)):
        if val < 0:
            return "color: #065F46; background-color: #D1FAE5; font-weight: bold;"
        if val > 0:
            return "color: #991B1B; background-color: #FEE2E2; font-weight: bold;"
    return ""


def render_file_summary(df, date_label, file_title):
    df_ai = run_ai_anomaly(df)
    st.subheader(f"📌 {file_title}-এর সারসংক্ষেপ ({date_label})")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("মোট সদস্য", f"{df_ai.get('Total Member', pd.Series([0])).sum():,.0f}")
    k2.metric("মোট সঞ্চয় স্থিতি", f"৳ {df_ai.get('Savings Balance', pd.Series([0])).sum():,.0f}")
    k3.metric("মোট ঋণ স্থিতি", f"৳ {df_ai.get('Loan Outstanding', pd.Series([0])).sum():,.0f}")
    k4.metric("মোট বকেয়া (Due)", f"৳ {df_ai.get('Total Due', pd.Series([0])).sum():,.0f}")
    par_vals = df_ai.get("PAR (%)", pd.Series([0]))
    k5.metric("গড় PAR (%)", f"{par_vals[par_vals != 0].mean() if (par_vals != 0).any() else 0:.2f}%")

    table_with_total = append_total_row(df_ai, label=f"{file_title} Total")
    st.dataframe(table_with_total, use_container_width=True, hide_index=True)

    st.markdown(f"#### 🤖 AI বিস্তারিত অবজারভেশন — {file_title}")
    obs_list = build_detailed_ai_observations(df_ai, file_title)
    obs_html = "<br>".join([f"• {item}" for item in obs_list])
    st.markdown(f'<div class="ai-box">{obs_html}</div>', unsafe_allow_html=True)
    return df_ai


# ------------------------------------------------------------------
# ৪. সাইডবার ও মূল ফ্লো
# ------------------------------------------------------------------
st.sidebar.header("📂 দুটি ফাইল আপলোড করুন")
file1 = st.sidebar.file_uploader("ফাইল ১ (বেস / পূর্ববর্তী)", type=["pdf", "xlsx", "csv"], key="file1")
file2 = st.sidebar.file_uploader("ফাইল ২ (তুলনামূলক / বর্তমান)", type=["pdf", "xlsx", "csv"], key="file2")

df1_ai = None
date1 = None
df2_ai = None
date2 = None

if file1 is not None:
    df1, date1 = load_any_file(file1)
    if df1 is None or df1.empty:
        st.error("ফাইল ১ থেকে ডেটা পড়া যায়নি।")
    else:
        df1_ai = render_file_summary(df1, date1, "ফাইল ১")

if file2 is not None:
    st.markdown("---")
    df2, date2 = load_any_file(file2)
    if df2 is None or df2.empty:
        st.error("ফাইল ২ থেকে ডেটা পড়া যায়নি।")
    else:
        df2_ai = render_file_summary(df2, date2, "ফাইল ২")

# ------------------------------------------------------------------
# ৫. ফাইল ১ বনাম ফাইল ২ তুলনামূলক চিত্র + Total রো + AI তুলনা
# ------------------------------------------------------------------
if df1_ai is not None and df2_ai is not None:
    st.markdown("---")
    st.subheader(f"⚖️ তুলনামূলক চিত্র: ফাইল ১ ({date1}) বনাম ফাইল ২ ({date2})")

    compare_cols = [
        c
        for c in ["Savings Balance", "Loan Outstanding", "Total Due", "PAR (%)", "OTR (%)"]
        if c in df1_ai.columns and c in df2_ai.columns
    ]

    if "Branch" in df1_ai.columns and "Branch" in df2_ai.columns and compare_cols:
        merged = pd.merge(
            df1_ai[["Branch"] + compare_cols],
            df2_ai[["Branch"] + compare_cols],
            on="Branch",
            suffixes=("_F1", "_F2"),
            how="outer",
        ).fillna(0)

        diff_df = pd.DataFrame({"Branch": merged["Branch"]})
        pos_cols, risk_cols = [], []

        for col in compare_cols:
            diff_col = f"{col} (পরিবর্তন)"
            diff_df[diff_col] = merged[f"{col}_F2"] - merged[f"{col}_F1"]
            if col in ["Total Due", "PAR (%)"]:
                risk_cols.append(diff_col)
            else:
                pos_cols.append(diff_col)

        diff_with_total = append_total_row(diff_df, label="Net Total Diff")

        styled = diff_with_total.style.format(precision=2)
        if pos_cols:
            styled = styled.map(style_positive_variance, subset=pos_cols)
        if risk_cols:
            styled = styled.map(style_risk_variance, subset=risk_cols)

        st.dataframe(styled, use_container_width=True, hide_index=True)

        # তুলনামূলক AI সারসংক্ষেপ
        st.markdown("#### 🧠 AI তুলনামূলক বিশ্লেষণ")
        sav_diff = diff_df["Savings Balance (পরিবর্তন)"].sum() if "Savings Balance (পরিবর্তন)" in diff_df.columns else 0.0
        due_diff = diff_df["Total Due (পরিবর্তন)"].sum() if "Total Due (পরিবর্তন)" in diff_df.columns else 0.0
        loan_diff = diff_df["Loan Outstanding (পরিবর্তন)"].sum() if "Loan Outstanding (পরিবর্তন)" in diff_df.columns else 0.0

        if abs(sav_diff) < 1e-6 and abs(due_diff) < 1e-6 and abs(loan_diff) < 1e-6:
            st.warning(
                "ফাইল ১ ও ফাইল ২-এর মূল আর্থিক সূচকে কোনো পরিবর্তন পাওয়া যায়নি (উভয় রিপোর্ট সম্ভবত একই তারিখের বা হুবহু অভিন্ন—যেমন আজকের `1.pdf` ও `2.pdf`)।"
            )
        else:
            comp_notes = [
                f"সঞ্চয় স্থিতির পরিবর্তন: **৳ {sav_diff:,.0f}**",
                f"ঋণ স্থিতির পরিবর্তন: **৳ {loan_diff:,.0f}**",
                f"মোট বকেয়ার পরিবর্তন: **৳ {due_diff:,.0f}**",
            ]
            st.markdown(f'<div class="ai-box">{"<br>".join(comp_notes)}</div>', unsafe_allow_html=True)

elif file1 is None and file2 is None:
    st.info("বাম পাশের সাইডবার থেকে ফাইল ১ এবং ফাইল ২ আপলোড করুন।")
