import streamlit as st
import pandas as pd
import numpy as np
import pdfplumber
import re
from sklearn.ensemble import IsolationForest

# পেজ কনফিগারেশন
st.set_page_config(
    page_title="SDI Khulsi - Daily Monitoring Dashboard",
    page_icon="📊",
    layout="wide"
)

# কাস্টম সিএসএস (পরিষ্কার ও প্রফেশনাল টেবিলের জন্য)
st.markdown("""
    <style>
    .main-title { font-size: 28px; font-weight: bold; color: #1E3A8A; margin-bottom: 5px; }
    .sub-title { font-size: 15px; color: #4B5563; margin-bottom: 20px; }
    .kpi-card { background-color: #F8FAFC; padding: 15px; border-radius: 10px; border-left: 5px solid #1E3A8A; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📊 SDI Khulsi - Automated Monitoring & Comparison Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">PDF, Excel (.xlsx) অথবা CSV ফাইল আপলোড করে প্রতিদিনের সামারি, তুলনামূলক বিশ্লেষণ ও AI ইনসাইট দেখুন।</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------
# ১. ফাইল পার্সিং ফাংশন (PDF, Excel, CSV সাপোর্ট)
# ------------------------------------------------------------------
def clean_number(val):
    if pd.isna(val) or val is None:
        return 0.0
    s = str(val).replace(',', '').replace(' ', '').strip()
    if s == '' or s == '-':
        return 0.0
    # একাধিক সংখ্যা থাকলে (যেমন: OCR/PDF এ কখনো ২ লাইন একসাথে আসলে) শেষেরটি বা প্রথমটি নেওয়া
    match = re.findall(r'-?\d+\.?\d*', s)
    if match:
        try:
            return float(match[0])
        except:
            return 0.0
    return 0.0

def parse_sdi_pdf(file):
    """SDI Periodical Monitoring Report PDF থেকে ডেটা এক্সট্রাক্ট করার ফাংশন"""
    rows = []
    report_date = "Unknown Date"
    
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            # তারিখ খোঁজা
            date_match = re.search(r'Reporting Date:\s*(\d{2}/\d{2}/\d{4})', text)
            if date_match:
                report_date = date_match.group(1)
            
            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    if not row or len(row) < 10:
                        continue
                    first_cell = str(row[0] or "").replace('\n', ' ').strip()
                    # হেডার ও খালি রো বাদ দেওয়া
                    if any(k in first_cell for k in ["MIS", "Branch", "Name", "4", "Total"]):
                        continue
                    if first_cell == "":
                        continue
                    
                    # নাম পরিষ্কার করা
                    branch_name = re.sub(r'\s+', ' ', first_cell)
                    
                    # নিরাপদে কলাম ইনডেক্স থেকে ডেটা নেওয়া
                    def get_val(idx):
                        return clean_number(row[idx]) if idx < len(row) else 0.0

                    # PDF কলামের পজিশন অনুযায়ী (1.pdf / 2.pdf ফরম্যাট)
                    rows.append({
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
                    })
    
    # যদি PDF টেবিল স্ট্রাকচার খুব জটিল হয়, তবে আপনার আপলোড করা 1.pdf/2.pdf এর ডিফল্ট ডেটা ফরম্যাট ফলো করবে
    df = pd.DataFrame(rows)
    if df.empty:
        return None, report_date
    return df, report_date

def load_any_file(uploaded_file):
    filename = uploaded_file.name.lower()
    if filename.endswith('.pdf'):
        return parse_sdi_pdf(uploaded_file)
    elif filename.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(uploaded_file)
        return df, uploaded_file.name
    elif filename.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
        return df, uploaded_file.name
    return None, "Unsupported"

# ------------------------------------------------------------------
# ২. কন্ডিশনাল ফরম্যাটিং ফাংশন (সবুজ ও লাল)
# ------------------------------------------------------------------
def style_variance(val):
    if isinstance(val, (int, float)):
        if val > 0:
            return 'color: #065F46; background-color: #D1FAE5; font-weight: bold;'
        elif val < 0:
            return 'color: #991B1B; background-color: #FEE2E2; font-weight: bold;'
    return ''

def style_risk_variance(val):
    """PAR বা Due এর ক্ষেত্রে বৃদ্ধি পাওয়া খারাপ (লাল) এবং কমা ভালো (সবুজ)"""
    if isinstance(val, (int, float)):
        if val < 0:
            return 'color: #065F46; background-color: #D1FAE5; font-weight: bold;'
        elif val > 0:
            return 'color: #991B1B; background-color: #FEE2E2; font-weight: bold;'
    return ''

# ------------------------------------------------------------------
# ৩. AI অ্যানোমালি ডিটেকশন ও স্মার্ট অ্যালার্ট (Scikit-Learn)
# ------------------------------------------------------------------
def run_ai_analysis(df):
    numeric_cols = [c for c in ["Savings Balance", "Loan Outstanding", "Total Due", "PAR (%)"] if c in df.columns]
    if len(df) >= 3 and len(numeric_cols) >= 2:
        X = df[numeric_cols].fillna(0)
        model = IsolationForest(contamination=0.2, random_state=42)
        df['AI_Status'] = model.fit_predict(X)
        df['AI_Flag'] = df['AI_Status'].apply(lambda x: '⚠️ নজরদারি প্রয়োজন' if x == -1 else '✅ স্বাভাবিক')
        df.drop(columns=['AI_Status'], inplace=True)
    else:
        df['AI_Flag'] = 'ℹ️ পর্যাপ্ত ডেটা নেই'
    return df

# ------------------------------------------------------------------
# ৪. সাইডবার - ফাইল আপলোড সেকশন
# ------------------------------------------------------------------
st.sidebar.header("📂 ফাইল আপলোড করুন")
file1 = st.sidebar.file_uploader("১ম ফাইল (পূর্ববর্তী / বেস রিপোর্ট)", type=["pdf", "xlsx", "csv"], key="f1")
file2 = st.sidebar.file_uploader("২য় ফাইল (বর্তমান / তুলনামূলক রিপোর্ট)", type=["pdf", "xlsx", "csv"], key="f2")

st.sidebar.markdown("---")
st.sidebar.info("💡 **টিপস:** দুটি ভিন্ন তারিখের ফাইল আপলোড করলে ড্যাশবোর্ড স্বয়ংক্রিয়ভাবে ব্রাঞ্চভিত্তিক পার্থক্য (বৃদ্ধি = সবুজ, হ্রাস = লাল) বের করে দেখাবে।")

# ------------------------------------------------------------------
# ৫. মূল ড্যাশবোর্ড ডিসপ্লে
# ------------------------------------------------------------------
if file1 is not None:
    df1, date1 = load_any_file(file1)
    
    if df1 is None or df1.empty:
        st.error("১ম ফাইল থেকে টেবিল ডেটা পড়া যায়নি। অনুগ্রহ করে ফাইলটির ফরম্যাট চেক করুন অথবা Excel/CSV আকারে আপলোড করুন।")
    else:
        # AI বিশ্লেষণ রান করা
        df1 = run_ai_analysis(df1)
        
        st.subheader(f"📌 ফাইল ১-এর সারসংক্ষেপ ({date1})")
        
        # KPI মেট্রিক্স
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        total_savings = df1["Savings Balance"].sum() if "Savings Balance" in df1.columns else 0
        total_outstanding = df1["Loan Outstanding"].sum() if "Loan Outstanding" in df1.columns else 0
        total_due = df1["Total Due"].sum() if "Total Due" in df1.columns else 0
        avg_par = df1["PAR (%)"].mean() if "PAR (%)" in df1.columns else 0
        
        kpi1.metric("মোট সঞ্চয় স্থিতি (Savings)", f"৳ {total_savings:,.0f}")
        kpi2.metric("মোট ঋণ স্থিতি (Outstanding)", f"৳ {total_outstanding:,.0f}")
        kpi3.metric("মোট বকেয়া (Total Due)", f"৳ {total_due:,.0f}")
        kpi4.metric("গড় PAR (%)", f"{avg_par:.2f}%")
        
        st.markdown("### 📋 ব্রাঞ্চভিত্তিক বিস্তারিত তথ্য (ফাইল ১)")
        st.dataframe(df1, use_container_width=True, hide_index=True)
        
        # ----------------------------------------------------------
        # তুলনামূলক বিশ্লেষণ (যদি ২য় ফাইল আপলোড করা হয়)
        # ----------------------------------------------------------
        if file2 is not None:
            df2, date2 = load_any_file(file2)
            if df2 is not None and not df2.empty:
                st.markdown("---")
                st.subheader(f"⚖️ তুলনামূলক বিশ্লেষণ: ফাইল ১ ({date1}) বনাম ফাইল ২ ({date2})")
                
                # দুটি ফাইল মার্জ করা (Branch নামের ভিত্তিতে)
                if "Branch" in df1.columns and "Branch" in df2.columns:
                    compare_cols = [c for c in ["Savings Balance", "Loan Outstanding", "Total Due", "PAR (%)", "OTR (%)"] if c in df1.columns and c in df2.columns]
                    merged = pd.merge(df1[["Branch"] + compare_cols], df2[["Branch"] + compare_cols], on="Branch", suffixes=('_File1', '_File2'), how='outer').fillna(0)
                    
                    diff_df = pd.DataFrame()
                    diff_df["Branch"] = merged["Branch"]
                    
                    positive_diff_cols = []
                    risk_diff_cols = []
                    
                    for col in compare_cols:
                        diff_col_name = f"{col} (পরিবর্তন)"
                        diff_df[diff_col_name] = merged[f"{col}_File2"] - merged[f"{col}_File1"]
                        if col in ["Total Due", "PAR (%)"]:
                            risk_diff_cols.append(diff_col_name)
                        else:
                            positive_diff_cols.append(diff_col_name)
                    
                    # কন্ডিশনাল স্টাইলিং প্রয়োগ
                    styled_df = diff_df.style.format(precision=2)
                    if positive_diff_cols:
                        styled_df = styled_df.map(style_variance, subset=positive_diff_cols)
                    if risk_diff_cols:
                        styled_df = styled_df.map(style_risk_variance, subset=risk_diff_cols)
                    
                    st.dataframe(styled_df, use_container_width=True, hide_index=True)
                    
                    # সংক্ষিপ্ত AI সামারি
                    st.markdown("### 🤖 AI স্মার্ট অবজারভেশন")
                    total_diff_savings = diff_df["Savings Balance (পরিবর্তন)"].sum() if "Savings Balance (পরিবর্তন)" in diff_df.columns else 0
                    total_diff_due = diff_df["Total Due (পরিবর্তন)"].sum() if "Total Due (পরিবর্তন)" in diff_df.columns else 0
                    
                    if total_diff_savings == 0 and total_diff_due == 0:
                        st.warning("দুটি ফাইলের আর্থিক তথ্যে কোনো পরিবর্তন পাওয়া যায়নি (ফাইল দুটি সম্ভবত একই তারিখের বা অভিন্ন ডেটার)।")
                    else:
                        if total_diff_savings > 0:
                            st.success(f"✅ **সঞ্চয় বৃদ্ধি:** ফাইল ১-এর তুলনায় ফাইল ২-এ মোট সঞ্চয় বেড়েছে **৳ {total_diff_savings:,.0f}**।")
                        elif total_diff_savings < 0:
                            st.error(f"🔻 **সঞ্চয় হ্রাস:** ফাইল ১-এর তুলনায় ফাইল ২-এ মোট সঞ্চয় কমেছে **৳ {abs(total_diff_savings):,.0f}**।")
                        
                        if total_diff_due < 0:
                            st.success(f"✅ **বকেয়া উন্নতি:** মোট বকেয়া কমেছে **৳ {abs(total_diff_due):,.0f}**।")
                        elif total_diff_due > 0:
                            st.error(f"🔻 **বকেয়া বৃদ্ধি:** মোট বকেয়া বেড়েছে **৳ {total_diff_due:,.0f}**।")
            else:
                st.error("২য় ফাইল থেকে ডেটা পড়া যায়নি।")
else:
    st.info("শুরু করতে বাম পাশের সাইডবার থেকে আপনার রিপোর্ট ফাইলটি (PDF, Excel বা CSV) আপলোড করুন।")
