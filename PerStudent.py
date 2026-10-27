"""
============================================================
🎓 Intelligent OBE Prediction System
------------------------------------------------------------
- Upload CSV
- Select ONE student
- See their predictions per course
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="OBE Prediction", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")

# ============================================================
# CSS
# ============================================================
st.markdown("""
<style>
    .main-header {font-size: 2.4rem; font-weight: bold; color: #4da6ff;
                  text-align: center; padding: 1rem 0;}
    .sub-header {text-align: center; color: #b0b0b0; font-size: 1.1rem;
                 margin-bottom: 2rem;}
    .prediction-high {background: linear-gradient(135deg, #1e5631, #28a745);
        color: #fff; padding: 1.5rem; border-radius: 12px;
        font-size: 1.6rem; text-align: center; font-weight: bold;
        border-left: 6px solid #4caf50;}
    .prediction-medium {background: linear-gradient(135deg, #856404, #ffc107);
        color: #fff; padding: 1.5rem; border-radius: 12px;
        font-size: 1.6rem; text-align: center; font-weight: bold;
        border-left: 6px solid #ffc107;}
    .prediction-low {background: linear-gradient(135deg, #721c24, #dc3545);
        color: #fff; padding: 1.5rem; border-radius: 12px;
        font-size: 1.6rem; text-align: center; font-weight: bold;
        border-left: 6px solid #ff5252;}
    .upload-box {background: rgba(77, 166, 255, 0.15);
        padding: 2rem; border-radius: 12px;
        border: 2px dashed #4da6ff; text-align: center;
        margin: 1rem 0; color: #e0e0e0;}
    .student-card {background: rgba(255,255,255,0.08);
        padding: 1.5rem; border-radius: 12px;
        border-left: 5px solid #4da6ff; margin: 1rem 0;}
    .course-card {background: rgba(255,255,255,0.05);
        padding: 1rem; border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.1);
        margin: 0.5rem 0;}
    .info-card {background: rgba(255,255,255,0.08);
        padding: 1.2rem; border-radius: 10px;
        border-left: 4px solid #4da6ff;
        margin: 0.5rem 0; color: #e0e0e0;}
    .info-card h3 {color: #4da6ff; margin-top: 0;}
    .info-card p {color: #c0c0c0; margin-bottom: 0;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODELS
# ============================================================
@st.cache_resource
def load_models():
    try:
        dt = joblib.load('models/dt.pkl')
        rf = joblib.load('models/rf.pkl')
        svm = joblib.load('models/svm.pkl')
        return {'Decision Tree': dt, 'Random Forest': rf, 'SVM': svm}
    except FileNotFoundError as e:
        st.error(f"⚠️ Model not found: {e}")
        st.info("Run: `python train_models.py`")
        st.stop()

MODELS = load_models()
FEATURES = ['Attendance', 'Quiz', 'CT', 'Assignment']
REQUIRED_COLS = ['Student_ID', 'Course_ID', 'Domain',
                 'Attendance', 'Quiz', 'CT', 'Assignment']
LATE_COLS = ['Midterm', 'Project', 'Presentation', 'Lab', 'Viva', 'Participation']

# ============================================================
# SESSION STATE
# ============================================================
if 'user_data' not in st.session_state:
    st.session_state.user_data = None

# ============================================================
# CLO/PLO CALCULATOR
# ============================================================
def compute_clo_plo_row(row):
    try:
        midterm = float(row.get('Midterm', 0) or 0)
        project = float(row.get('Project', 0) or 0)
        presentation = float(row.get('Presentation', 0) or 0)
        lab = float(row.get('Lab', 0) or 0)
        viva = float(row.get('Viva', 0) or 0)
        participation = float(row.get('Participation', 0) or 0)

        clo1 = midterm
        clo2 = project
        clo3 = 0.6 * project + 0.4 * presentation
        clo4 = 0.5 * lab + 0.3 * viva + 0.2 * participation
        clo_avg = np.mean([clo1, clo2, clo3, clo4])

        plo1 = clo1
        plo2 = 0.7 * clo1 + 0.3 * clo2
        plo3 = 0.7 * clo3 + 0.3 * clo2
        plo5 = 0.5 * clo3 + 0.5 * clo4
        plo9 = clo4
        plo10 = 0.4 * clo3 + 0.6 * clo4
        plo_avg = np.mean([plo1, plo2, plo3, plo5, plo9, plo10])

        if clo_avg >= 70:
            level = 'High'
        elif clo_avg >= 60:
            level = 'Medium'
        else:
            level = 'Low'

        return pd.Series({
            'CLO1': round(clo1, 2), 'CLO2': round(clo2, 2),
            'CLO3': round(clo3, 2), 'CLO4': round(clo4, 2),
            'CLO_Average': round(clo_avg, 2),
            'PLO1': round(plo1, 2), 'PLO2': round(plo2, 2),
            'PLO3': round(plo3, 2), 'PLO5': round(plo5, 2),
            'PLO9': round(plo9, 2), 'PLO10': round(plo10, 2),
            'PLO_Average': round(plo_avg, 2),
            'True_Level': level
        })
    except Exception:
        return pd.Series({k: np.nan for k in
            ['CLO1','CLO2','CLO3','CLO4','CLO_Average',
             'PLO1','PLO2','PLO3','PLO5','PLO9','PLO10',
             'PLO_Average','True_Level']})

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("# 🎓 OBE Prediction")
st.sidebar.markdown("---")

mode = st.sidebar.radio(
    "📍 Mode",
    ["👤 Single Student", "👥 All Students"]
)

st.sidebar.markdown("---")

if st.session_state.user_data is not None:
    st.sidebar.success(f"✅ {len(st.session_state.user_data)} rows loaded")
    if st.sidebar.button("🗑️ Upload New File"):
        st.session_state.user_data = None
        st.rerun()
else:
    st.sidebar.warning("⏳ No file uploaded")

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="main-header">🎓 Intelligent OBE Prediction System</div>',
            unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload CSV → Select Student → Get Prediction</div>',
            unsafe_allow_html=True)
st.markdown("---")

# ============================================================
# STEP 1: FILE UPLOAD
# ============================================================
if st.session_state.user_data is None:
    st.markdown("## 📁 Upload Your CSV")

    st.markdown("""
    <div class="upload-box">
        <h3>📂 Click "Browse files" below</h3>
        <p>Select your CSV file from the file manager</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose CSV",
        type=['csv'],
        help="Required: Student_ID, Course_ID, Domain, Attendance, Quiz, CT, Assignment",
        key='uploader'
    )

    if uploaded_file is None:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class="info-card">
                <h3>✅ Required Columns</h3>
                <p><code>Student_ID, Course_ID, Domain</code></p>
                <p><code>Attendance, Quiz, CT, Assignment</code></p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="info-card">
                <h3>📌 Optional Columns</h3>
                <p><code>Midterm, Project, Presentation</code></p>
                <p><code>Lab, Viva, Participation</code></p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 📄 Example CSV")
        example = pd.DataFrame({
            'Student_ID': ['S001', 'S001', 'S002', 'S003'],
            'Course_ID': ['CSE101', 'MATH101', 'CSE101', 'HUM101'],
            'Domain': ['Engineering', 'Basic Science', 'Engineering', 'Humanities'],
            'Attendance': [85, 70, 60, 90],
            'Quiz': [72, 65, 55, 88],
            'CT': [65, 60, 50, 85],
            'Assignment': [80, 72, 65, 92]
        })
        st.dataframe(example, use_container_width=True)

        st.stop()

    try:
        user_df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Cannot read: {e}")
        st.stop()

    missing = [c for c in REQUIRED_COLS if c not in user_df.columns]
    if missing:
        st.error(f"❌ Missing: **{', '.join(missing)}**")
        st.stop()

    clean = user_df.copy()
    for col in ['Attendance', 'Quiz', 'CT', 'Assignment']:
        clean[col] = pd.to_numeric(clean[col], errors='coerce')
    clean = clean.dropna(subset=['Attendance', 'Quiz', 'CT', 'Assignment']).reset_index(drop=True)

    if len(clean) == 0:
        st.error("❌ No valid rows")
        st.stop()

    st.session_state.user_data = clean
    st.success(f"✅ Loaded: {uploaded_file.name} — {len(clean)} rows")
    st.rerun()

# ============================================================
# DATA LOADED → WORK WITH IT
# ============================================================
df = st.session_state.user_data

# ============================================================
# MODE 1: SINGLE STUDENT
# ============================================================
if mode == "👤 Single Student":
    st.markdown("## 👤 Select Student")

    students = sorted(df['Student_ID'].astype(str).unique().tolist())

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_student = st.selectbox(
            "🎯 Choose Student ID",
            students,
            help="সেই student-এর সব course-এর prediction দেখাবে"
        )
    with col2:
        st.write("")
        st.write("")
        st.metric("📚 Courses", df[df['Student_ID'].astype(str) == selected_student]['Course_ID'].nunique())

    # Get this student's data
    sdf = df[df['Student_ID'].astype(str) == selected_student].copy()

    # Student summary card
    st.markdown(f"""
    <div class="student-card">
        <h3>🎓 Student: {selected_student}</h3>
        <p><b>Total Courses:</b> {len(sdf)} &nbsp; | &nbsp;
        <b>Domains:</b> {', '.join(sdf['Domain'].unique())}</p>
    </div>
    """, unsafe_allow_html=True)

    # Show all courses for this student
    st.markdown("### 📋 This Student's Courses")
    st.dataframe(
        sdf[['Course_ID', 'Domain', 'Attendance', 'Quiz', 'CT', 'Assignment']],
        use_container_width=True
    )

    # Model + Predict
    st.markdown("### 🤖 Predict")
    col1, col2 = st.columns([2, 1])
    with col1:
        model_choice = st.selectbox(
            "ML Model",
            list(MODELS.keys()),
            help="SVM = highest accuracy",
            key='single_model'
        )
    with col2:
        st.write("")
        st.write("")
        predict_btn = st.button("🚀 Predict This Student",
                                type='primary',
                                use_container_width=True)

    if predict_btn:
        model = MODELS[model_choice]
        X = sdf[FEATURES].to_numpy(dtype=float)

        with st.spinner("🔮 Predicting..."):
            preds = model.predict(X)
            probas = model.predict_proba(X)
            classes = model.classes_

        sdf['Predicted_Level'] = preds
        sdf['Confidence_%'] = [
            round(probas[i][list(classes).index(preds[i])] * 100, 2)
            for i in range(len(preds))
        ]
        for i, cls in enumerate(classes):
            sdf[f'P_{cls}_%'] = [round(p[i] * 100, 2) for p in probas]

        # CLO/PLO
        has_late = all(c in sdf.columns for c in LATE_COLS)
        if has_late:
            clo_plo = sdf.apply(compute_clo_plo_row, axis=1)
            sdf = pd.concat([sdf, clo_plo], axis=1)

        # ---------- OVERALL STUDENT RESULT ----------
        st.markdown("---")
        st.markdown(f"## 🎯 Prediction for **{selected_student}**")

        # Overall level (based on worst course)
        level_priority = {'Low': 0, 'Medium': 1, 'High': 2}
        worst_level = min(sdf['Predicted_Level'],
                          key=lambda x: level_priority.get(x, 3))
        avg_conf = round(sdf['Confidence_%'].mean(), 2)

        if worst_level == 'High':
            st.markdown(f'<div class="prediction-high">✅ Overall: HIGH (Avg Conf: {avg_conf}%)</div>',
                        unsafe_allow_html=True)
        elif worst_level == 'Medium':
            st.markdown(f'<div class="prediction-medium">⚠️ Overall: MEDIUM (Avg Conf: {avg_conf}%)</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="prediction-low">🚨 Overall: LOW — At Risk! (Avg Conf: {avg_conf}%)</div>',
                        unsafe_allow_html=True)

        st.caption("⚠️ Overall level = worst predicted course level (conservative)")

        # Per-course breakdown
        st.markdown("### 📊 Per-Course Prediction")

        for _, row in sdf.iterrows():
            emoji = {'High': '✅', 'Medium': '⚠️', 'Low': '🚨'}[row['Predicted_Level']]
            color = {'High': '#28a745', 'Medium': '#ffc107', 'Low': '#dc3545'}[row['Predicted_Level']]

            st.markdown(f"""
            <div class="course-card">
                <h4>{emoji} {row['Course_ID']} — {row['Domain']}</h4>
                <p><b>Predicted:</b> <span style="color:{color};font-weight:bold;">{row['Predicted_Level']}</span>
                &nbsp; | &nbsp; <b>Confidence:</b> {row['Confidence_%']}%</p>
                <p style="color:#888;font-size:0.9rem;">
                Attendance: {row['Attendance']} | Quiz: {row['Quiz']} |
                CT: {row['CT']} | Assignment: {row['Assignment']}
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Confidence chart
        st.markdown("### 📈 Confidence by Course")
        fig = px.bar(
            sdf, x='Course_ID', y='Confidence_%',
            color='Predicted_Level',
            color_discrete_map={'High': '#28a745',
                                'Medium': '#ffc107',
                                'Low': '#dc3545'},
            text_auto='.1f',
            title=f"{selected_student}'s Prediction Confidence"
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e0e0e0')
        )
        st.plotly_chart(fig, use_container_width=True)

        # CLO/PLO
        if has_late and 'CLO_Average' in sdf.columns:
            st.markdown("### 📚 CLO / PLO for This Student")

            col1, col2 = st.columns(2)
            with col1:
                clo_cols = ['CLO1', 'CLO2', 'CLO3', 'CLO4']
                clo_avg = sdf[clo_cols].mean()
                fig = px.bar(
                    x=['CLO1', 'CLO2', 'CLO3', 'CLO4'],
                    y=clo_avg.values,
                    color=['CLO1', 'CLO2', 'CLO3', 'CLO4'],
                    text_auto='.1f',
                    title="CLO Attainment"
                )
                fig.add_hline(y=70, line_dash="dash", line_color="green")
                fig.add_hline(y=60, line_dash="dash", line_color="orange")
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#e0e0e0')
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                plo_cols = ['PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9', 'PLO10']
                plo_avg = sdf[plo_cols].mean()
                fig = go.Figure(data=go.Scatterpolar(
                    r=plo_avg.values, theta=plo_cols,
                    fill='toself', line_color='#4da6ff'
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0,100],
                                                color='#e0e0e0'),
                               bgcolor='rgba(0,0,0,0)'),
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#e0e0e0'),
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)

        # Recommendations
        st.markdown("### 💡 Recommendation")
        if worst_level == 'Low':
            st.error(f"🚨 **{selected_student}** is at risk. "
                     f"Immediate intervention needed for: "
                     f"**{', '.join(sdf[sdf['Predicted_Level']=='Low']['Course_ID'].tolist())}**")
        elif worst_level == 'Medium':
            st.warning(f"⚠️ **{selected_student}** needs monitoring. "
                       f"Focus on: **{', '.join(sdf[sdf['Predicted_Level']=='Medium']['Course_ID'].tolist())}**")
        else:
            st.success(f"✅ **{selected_student}** is on track in all courses!")

        # Download this student's report
        st.markdown("### 📥 Download This Student's Report")
        st.download_button(
            f"⬇️ {selected_student}_report.csv",
            data=sdf.to_csv(index=False),
            file_name=f"{selected_student}_report.csv",
            mime="text/csv",
            use_container_width=True
        )

# ============================================================
# MODE 2: ALL STUDENTS
# ============================================================
else:
    st.markdown("## 👥 All Students Overview")

    students = sorted(df['Student_ID'].astype(str).unique().tolist())

    c1, c2, c3 = st.columns(3)
    c1.metric("👥 Total Students", len(students))
    c2.metric("📚 Total Courses", df['Course_ID'].nunique())
    c3.metric("📝 Total Records", len(df))

    col1, col2 = st.columns([2, 1])
    with col1:
        model_choice = st.selectbox("ML Model", list(MODELS.keys()),
                                     key='all_model')
    with col2:
        st.write("")
        st.write("")
        predict_all = st.button("🚀 Predict All Students",
                                 type='primary',
                                 use_container_width=True)

    if predict_all:
        model = MODELS[model_choice]
        X = df[FEATURES].to_numpy(dtype=float)

        with st.spinner("🔮 Predicting all..."):
            preds = model.predict(X)
            probas = model.predict_proba(X)
            classes = model.classes_

        df['Predicted_Level'] = preds
        df['Confidence_%'] = [
            round(probas[i][list(classes).index(preds[i])] * 100, 2)
            for i in range(len(preds))
        ]

        has_late = all(c in df.columns for c in LATE_COLS)
        if has_late:
            clo_plo = df.apply(compute_clo_plo_row, axis=1)
            df = pd.concat([df, clo_plo], axis=1)

        st.session_state.user_data = df

        st.markdown("---")
        st.markdown("## 🎯 All Students Results")

        counts = df['Predicted_Level'].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("✅ High", counts.get('High', 0))
        c2.metric("⚠️ Medium", counts.get('Medium', 0))
        c3.metric("🚨 Low (At-Risk)", counts.get('Low', 0))

        # Overall pie
        fig = px.pie(values=counts.values, names=counts.index, hole=0.4,
                     color=counts.index,
                     color_discrete_map={'High': '#28a745',
                                         'Medium': '#ffc107',
                                         'Low': '#dc3545'},
                     title="Overall Distribution")
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e0e0e0')
        )
        st.plotly_chart(fig, use_container_width=True)

        # Student summary
        st.subheader("📋 Student-wise Summary")
        summary = df.groupby('Student_ID').agg({
            'Predicted_Level': lambda x: min(x, key=lambda v: {'Low': 0, 'Medium': 1, 'High': 2}.get(v, 3)),
            'Confidence_%': 'mean',
            'Course_ID': 'count'
        }).reset_index()
        summary.columns = ['Student_ID', 'Overall_Level', 'Avg_Confidence', 'Total_Courses']
        summary['Avg_Confidence'] = summary['Avg_Confidence'].round(2)

        st.dataframe(summary, use_container_width=True)

        # At-risk
        at_risk = summary[summary['Overall_Level'] == 'Low']
        if len(at_risk) > 0:
            st.error(f"🚨 **{len(at_risk)} at-risk students**")
            st.dataframe(at_risk, use_container_width=True)

        # Download
        st.download_button(
            "⬇️ Download All Results (CSV)",
            data=df.to_csv(index=False),
            file_name="all_students_results.csv",
            mime="text/csv",
            use_container_width=True
        )
