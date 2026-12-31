import io
import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from openpyxl.styles import Font, PatternFill, Alignment
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="SDI Khulsi - 36-Column Regional Dashboard",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title { font-size: 26px; font-weight: bold; color: #1E3A8A; margin-bottom: 4px; }
    .sub-title { font-size: 14px; color: #4B5563; margin-bottom: 16px; }
    .ai-box {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #1E3A8A;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 14px;
        line-height: 1.65;
    }
    .alert-box {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 5px solid #DC2626;
        padding: 12px;
        border-radius: 8px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">📊 SDI Khulsi - Full 36-Column Regional Monitoring Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">কলাম ১–৩৬ পার্সিং, টার্গেট-ভিত্তিক র‍্যাঙ্কিং, WhatsApp সামারি, মাল্টি-শিট Excel এক্সপোর্ট ও AI অ্যাকশন প্ল্যান।</div>',
    unsafe_allow_html=True,
)

# ১–৩৬ নম্বর কলামের নির্দিষ্ট তালিকা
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
CORE_VIEW_COLS = [
    "2. Branch Name",
    "5. Cash in Hand",
    "6. Cash at Bank",
    "13. Savings Balance",
    "23. Loan Collection (Total)",
    "26. Overdue",
    "27. Total Due",
    "28. Outstanding",
    "32. Borrower coverage (%)",
    "33. OTR (%)",
    "34. CRR (%)",
    "35. Portfolio at Risk (%)",
    "36. Delinquency rate (%)",
    "AI_Flag",
]
DUE_VIEW_COLS = [
    "2. Branch Name",
    "19. Loan Recoverable",
    "20. Loan Collection (Regular Loan)",
    "21. Loan Collection (Loan Due)",
    "22. Loan Collection (Loan Advance)",
    "23. Loan Collection (Total)",
    "24. Periodical Due",
    "25. Current Due",
    "26. Overdue",
    "27. Total Due",
    "29. Due Loan Outstanding",
    "31. No of due borrower",
    "AI_Flag",
]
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


# ------------------------------------------------------------------
# ১. হেল্পার ও ফাইল পার্সিং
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


def parse_sdi_pdf_1_to_36(uploaded_file):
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
                    sl, branch = cells[0], cells[1]
                    if sl == "1" and branch == "2":
                        continue
                    if sl.lower() in ("sl no", "") and branch.lower() in ("branch name", ""):
                        continue

                    record = {}
                    for i, col_name in enumerate(COL_NAMES_1_TO_36):
                        record[col_name] = cells[i] if i in (0, 1) else clean_num(cells[i])

                    if branch.lower() == "total":
                        record[BRANCH_COL] = "Total"
                        pdf_total_row = record
                    else:
                        rows.append(record)

    df = pd.DataFrame(rows)
    return (None if df.empty else df), report_date, pdf_total_row


def load_any_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        df, dt, pdf_total = parse_sdi_pdf_1_to_36(uploaded_file)
        return df, dt, f"{uploaded_file.name} ({dt})", pdf_total
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file), "Excel", uploaded_file.name, None
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file), "CSV", uploaded_file.name, None
    return None, "Unsupported", "Unsupported", None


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


# ------------------------------------------------------------------
# ২. AI অ্যানোমালি, অ্যাকশন প্ল্যান ও ভ্যালিডেশন
# ------------------------------------------------------------------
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


def build_ai_action_plan(df, title, cash_limit, otr_target, par_target, pdf_total=None):
    notes = []
    alerts = []

    # ১) Due Consistency Check (25 + 26 == 27)
    if {"25. Current Due", "26. Overdue", "27. Total Due", BRANCH_COL}.issubset(df.columns):
        diff_due = (df["25. Current Due"] + df["26. Overdue"] - df["27. Total Due"]).abs()
        mismatch = df[diff_due > 2]
        if not mismatch.empty:
            names = ", ".join(mismatch[BRANCH_COL].astype(str))
            alerts.append(f"**Due অমিল:** {names} ব্রাঞ্চে `Current Due + Overdue != Total Due`।")

    # ২) MIS / AIS LAG চেক (কলাম ৩ ও ৪)
    for col, lbl in [("3. MIS LAG", "MIS LAG"), ("4. AIS LAG", "AIS LAG")]:
        if col in df.columns:
            lagged = df[df[col] > 0]
            if not lagged.empty:
                names = ", ".join(lagged[BRANCH_COL].astype(str))
                alerts.append(f"**{lbl} অ্যালার্ট:** {names} ব্রাঞ্চে {lbl} ০-এর বেশি—তাৎক্ষণিক আপডেট করুন।")

    # ৩) Cash in Hand অ্যালার্ট (কলাম ৫)
    if {"5. Cash in Hand", BRANCH_COL}.issubset(df.columns):
        high_cash = df[df["5. Cash in Hand"] > cash_limit]
        if not high_cash.empty:
            for _, r in high_cash.iterrows():
                alerts.append(
                    f"**অতিরিক্ত ক্যাশ ইন হ্যান্ড:** **{r[BRANCH_COL]}** ব্রাঞ্চে ৳ {r['5. Cash in Hand']:,.0f} আছে (সীমা ৳ {cash_limit:,.0f})—নিরাপত্তার স্বার্থে ব্যাংকে জমা দিন।"
                )

    # ৪) টার্গেট বনাম অর্জন ও সঞ্চয় আদায়
    if {"10. Savings Realizable", "11. Savings Realized"}.issubset(df.columns):
        r_able = df["10. Savings Realizable"].sum()
        r_ized = df["11. Savings Realized"].sum()
        if r_able > 0:
            notes.append(f"**সঞ্চয় আদায়ের হার:** ৳ {r_ized:,.0f} / ৳ {r_able:,.0f} ({(r_ized / r_able) * 100:.2f}%)।")

    if pdf_total:
        notes.append(
            f"**PDF Total (কলাম ৩২–৩৬):** Coverage **{pdf_total['32. Borrower coverage (%)']:.2f}%** | "
            f"OTR **{pdf_total['33. OTR (%)']:.2f}%** | CRR **{pdf_total['34. CRR (%)']:.2f}%** | "
            f"PAR **{pdf_total['35. Portfolio at Risk (%)']:.2f}%** | Delinquency **{pdf_total['36. Delinquency rate (%)']:.2f}%**।"
        )

    if "33. OTR (%)" in df.columns:
        low_otr = df[(df["33. OTR (%)"] > 0) & (df["33. OTR (%)"] < otr_target)]
        if not low_otr.empty:
            names = ", ".join(low_otr[BRANCH_COL].astype(str))
            notes.append(f"**OTR টার্গেট ({otr_target}%) নিচে:** {names}।")

    if "35. Portfolio at Risk (%)" in df.columns:
        high_par = df[df["35. Portfolio at Risk (%)"] > par_target]
        if not high_par.empty:
            names = ", ".join(high_par[BRANCH_COL].astype(str))
            notes.append(f"**PAR টার্গেট ({par_target}%) অতিক্রম:** {names}।")

    if "AI_Flag" in df.columns:
        flagged = df[df["AI_Flag"].astype(str).str.contains("নজরদারি", na=False)]
        if not flagged.empty and BRANCH_COL in df.columns:
            notes.append(f"**AI Anomaly ({title}):** {', '.join(flagged[BRANCH_COL].astype(str))} ব্রাঞ্চ পর্যালোচনা করুন।")

    return notes, alerts


def build_leaderboard(df, otr_target, par_target):
    """OTR ও PAR এর ভিত্তিতে ব্রাঞ্চ র‍্যাঙ্কিং"""
    needed = {BRANCH_COL, "33. OTR (%)", "34. CRR (%)", "35. Portfolio at Risk (%)", "36. Delinquency rate (%)"}
    if not needed.issubset(df.columns):
        return None
    lb = df[[BRANCH_COL, "33. OTR (%)", "34. CRR (%)", "35. Portfolio at Risk (%)", "36. Delinquency rate (%)"]].copy()
    lb["Score"] = lb["33. OTR (%)"] + lb["34. CRR (%)"] - lb["35. Portfolio at Risk (%)"] - lb["36. Delinquency rate (%)"]
    lb = lb.sort_values(by="Score", ascending=False).reset_index(drop=True)
    lb.insert(0, "Rank", np.arange(1, len(lb) + 1))
    lb["OTR Status"] = lb["33. OTR (%)"].apply(lambda x: "✅" if x >= otr_target else ("⚪" if x == 0 else "🔴"))
    lb["PAR Status"] = lb["35. Portfolio at Risk (%)"].apply(lambda x: "✅" if x <= par_target else "🔴")
    return lb


def generate_whatsapp_summary(df, label, pdf_total=None):
    otr = pdf_total["33. OTR (%)"] if pdf_total else avg_nonzero(df.get("33. OTR (%)", pd.Series([0])))
    crr = pdf_total["34. CRR (%)"] if pdf_total else avg_nonzero(df.get("34. CRR (%)", pd.Series([0])))
    par = pdf_total["35. Portfolio at Risk (%)"] if pdf_total else avg_nonzero(df.get("35. Portfolio at Risk (%)", pd.Series([0])))
    delinq = pdf_total["36. Delinquency rate (%)"] if pdf_total else avg_nonzero(df.get("36. Delinquency rate (%)", pd.Series([0])))

    sav = df.get("13. Savings Balance", pd.Series([0])).sum()
    overdue = df.get("26. Overdue", pd.Series([0])).sum()
    total_due = df.get("27. Total Due", pd.Series([0])).sum()
    outstanding = df.get("28. Outstanding", pd.Series([0])).sum()

    best_otr_branch = ""
    if {"33. OTR (%)", BRANCH_COL}.issubset(df.columns) and (df["33. OTR (%)"] > 0).any():
        top = df.loc[df["33. OTR (%)"].idxmax()]
        best_otr_branch = f"\n🏆 সেরা OTR: {top[BRANCH_COL]} ({top['33. OTR (%)']:.2f}%)"

    worst_par_branch = ""
    if {"35. Portfolio at Risk (%)", BRANCH_COL}.issubset(df.columns) and (df["35. Portfolio at Risk (%)"] > 0).any():
        wp = df.loc[df["35. Portfolio at Risk (%)"].idxmax()]
        worst_par_branch = f"\n⚠️ সর্বোচ্চ PAR: {wp[BRANCH_COL]} ({wp['35. Portfolio at Risk (%)']:.2f}%)"

    return (
        f"*SDI Khulsi - Daily Monitoring Summary*\n"
        f"📅 রিপোর্ট: {label}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"💰 Savings Balance: ৳ {sav:,.0f}\n"
        f"🏦 Loan Outstanding: ৳ {outstanding:,.0f}\n"
        f"📌 Overdue: ৳ {overdue:,.0f}\n"
        f"📌 Total Due: ৳ {total_due:,.0f}\n"
        f"📊 OTR: {otr:.2f}% | CRR: {crr:.2f}%\n"
        f"📉 PAR: {par:.2f}% | Delinquency: {delinq:.2f}%"
        f"{best_otr_branch}{worst_par_branch}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"_Sent via Regional Monitoring Dashboard_"
    )


def build_excel_report(df1_tbl, df2_tbl, diff_tbl, notes_all):
    """মাল্টি-শিট ফরম্যাটেড Excel ফাইল মেমরিতে তৈরি করে"""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        if df1_tbl is not None:
            df1_tbl.to_excel(writer, sheet_name="File1_Full", index=False)
        if df2_tbl is not None:
            df2_tbl.to_excel(writer, sheet_name="File2_Full", index=False)
        if diff_tbl is not None:
            diff_tbl.to_excel(writer, sheet_name="Comparison", index=False)
        pd.DataFrame({"AI Observations & Action Plan": notes_all}).to_excel(
            writer, sheet_name="AI_Summary", index=False
        )

        # হেডার স্টাইলিং
        header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for ws in writer.book.worksheets:
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for col_cells in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells[:20])
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 3, 14), 38)
            ws.freeze_panes = "B2"

    output.seek(0)
    return output.getvalue()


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


def filter_view_columns(df, view_mode):
    if view_mode == "Core View (জরুরি কলাম)":
        cols = [c for c in CORE_VIEW_COLS if c in df.columns]
        return df[cols] if cols else df
    if view_mode == "Due Breakdown (কলাম ১৯–৩১)":
        cols = [c for c in DUE_VIEW_COLS if c in df.columns]
        return df[cols] if cols else df
    return df


def render_file_section(df, label, title, view_mode, cash_limit, otr_target, par_target, pdf_total=None):
    df_ai = run_ai_anomaly(df)
    st.subheader(f"📌 {title}-এর সারসংক্ষেপ — {label}")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("13. Savings Balance", f"৳ {df_ai.get('13. Savings Balance', pd.Series([0])).sum():,.0f}")
    k2.metric("26. Overdue", f"৳ {df_ai.get('26. Overdue', pd.Series([0])).sum():,.0f}")
    k3.metric("27. Total Due", f"৳ {df_ai.get('27. Total Due', pd.Series([0])).sum():,.0f}")
    k4.metric("28. Outstanding", f"৳ {df_ai.get('28. Outstanding', pd.Series([0])).sum():,.0f}")
    k5.metric("33. OTR (%)", f"{(pdf_total['33. OTR (%)'] if pdf_total else avg_nonzero(df_ai.get('33. OTR (%)', pd.Series([0])))):.2f}%")
    k6.metric("35. PAR (%)", f"{(pdf_total['35. Portfolio at Risk (%)'] if pdf_total else avg_nonzero(df_ai.get('35. Portfolio at Risk (%)', pd.Series([0])))):.2f}%")

    full_tbl = append_total_row(df_ai, label=f"{title} Total", override_total=pdf_total)
    shown_tbl = filter_view_columns(full_tbl, view_mode)
    st.dataframe(shown_tbl, use_container_width=True, hide_index=True)

    # AI অ্যাকশন প্ল্যান ও অ্যালার্ট
    notes, alerts = build_ai_action_plan(df_ai, title, cash_limit, otr_target, par_target, pdf_total)
    if alerts:
        st.markdown(f'<div class="alert-box"><b>🚨 সতর্কবার্তা — {title}</b><br>{"<br>".join(f"• {a}" for a in alerts)}</div>', unsafe_allow_html=True)
    if notes:
        st.markdown(f'<div class="ai-box"><b>🤖 AI অবজারভেশন ও অ্যাকশন প্ল্যান — {title}</b><br>{"<br>".join(f"• {n}" for n in notes)}</div>', unsafe_allow_html=True)

    # ব্রাঞ্চ লিডারবোর্ড ও WhatsApp সামারি
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        lb = build_leaderboard(df_ai, otr_target, par_target)
        if lb is not None:
            st.markdown(f"#### 🏆 ব্রাঞ্চ লিডারবোর্ড — {title}")
            st.dataframe(lb, use_container_width=True, hide_index=True)
    with c_right:
        st.markdown(f"#### 💬 WhatsApp সামারি — {title}")
        wa_text = generate_whatsapp_summary(df_ai, label, pdf_total)
        st.code(wa_text, language=None)

    return df_ai, full_tbl, notes + alerts


# ------------------------------------------------------------------
# ৩. সাইডবার কন্ট্রোল ও ফাইল আপলোড
# ------------------------------------------------------------------
st.sidebar.header("📂 ফাইল আপলোড")
f1 = st.sidebar.file_uploader("ফাইল ১ (বেস / পূর্ববর্তী)", type=["pdf", "xlsx", "csv"], key="f1")
f2 = st.sidebar.file_uploader("ফাইল ২ (তুলনামূলক / বর্তমান)", type=["pdf", "xlsx", "csv"], key="f2")

st.sidebar.markdown("---")
st.sidebar.header("🎯 টার্গেট ও ভিউ সেটিংস")
view_mode = st.sidebar.radio(
    "টেবিল ভিউ নির্বাচন করুন:",
    ["Core View (জরুরি কলাম)", "Full 36-Column View (১–৩৬)", "Due Breakdown (কলাম ১৯–৩১)"],
)
otr_target = st.sidebar.number_input("OTR টার্গেট (%)", min_value=0.0, max_value=100.0, value=95.0, step=1.0)
par_target = st.sidebar.number_input("সর্বোচ্চ সহনীয় PAR (%)", min_value=0.0, max_value=100.0, value=5.0, step=0.5)
cash_limit = st.sidebar.number_input("Cash in Hand সতর্কতা সীমা (৳)", min_value=0, value=100000, step=10000)

df1 = df2 = None
df1_tbl = df2_tbl = diff_tbl = None
date1 = date2 = ""
lbl1 = lbl2 = ""
all_notes = []

if f1 is not None:
    d1, date1, lbl1, tot1 = load_any_file(f1)
    if d1 is not None and not d1.empty:
        df1, df1_tbl, n1 = render_file_section(d1, lbl1, "ফাইল ১", view_mode, cash_limit, otr_target, par_target, tot1)
        all_notes.extend([f"[File 1] {x}" for x in n1])
    else:
        st.error("ফাইল ১ থেকে ৩৬-কলাম ডেটা পড়া যায়নি।")

if f2 is not None:
    st.markdown("---")
    d2, date2, lbl2, tot2 = load_any_file(f2)
    if d2 is not None and not d2.empty:
        df2, df2_tbl, n2 = render_file_section(d2, lbl2, "ফাইল ২", view_mode, cash_limit, otr_target, par_target, tot2)
        all_notes.extend([f"[File 2] {x}" for x in n2])
    else:
        st.error("ফাইল ২ থেকে ৩৬-কলাম ডেটা পড়া যায়নি।")

if df1 is not None and df2 is not None and BRANCH_COL in df1.columns and BRANCH_COL in df2.columns:
    st.markdown("---")
    st.subheader(f"⚖️ তুলনামূলক চিত্র (কলাম ৩–৩৬): {lbl1} বনাম {lbl2}")

    if date1 != "Unknown Date" and date1 == date2 and date1 not in ("Excel", "CSV"):
        st.warning(f"⚠️ সতর্কবার্তা: ফাইল ১ এবং ফাইল ২ উভয়ের তারিখ একই (**{date1}**)।")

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

    diff_tbl = append_total_row(diff, label="Net Total Diff")
    styled = diff_tbl.style.format(precision=2)
    if pos_cols:
        styled = styled.map(style_pos, subset=pos_cols)
    if risk_cols:
        styled = styled.map(style_risk, subset=risk_cols)
    st.dataframe(styled, use_container_width=True, hide_index=True)

# মাল্টি-শিট Excel ডাউনলোড বাটন
if df1_tbl is not None or df2_tbl is not None:
    st.markdown("---")
    excel_bytes = build_excel_report(df1_tbl, df2_tbl, diff_tbl, all_notes or ["No observations."])
    st.download_button(
        label="📥 সম্পূর্ণ মাল্টি-শিট Excel রিপোর্ট ডাউনলোড (.xlsx)",
        data=excel_bytes,
        file_name="SDI_Khulsi_Monitoring_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
elif f1 is None and f2 is None:
    st.info("বাম পাশের সাইডবার থেকে ফাইল ১ এবং ফাইল ২ আপলোড করুন।")
