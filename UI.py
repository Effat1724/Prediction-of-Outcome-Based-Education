"""
============================================================
🎓  OBE Prediction System
------------------------------------------------------------
Two modes:
   Upload CSV     → Predict from uploaded file
   Manual Entry   → Predict by typing student info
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
# UNIVERSITY FULL MARKS (for normalization to 0–100)
# ============================================================
FULL_MARKS = {
    'Attendance':    100,
    'Quiz':          20,
    'CT':            20,
    'Assignment':    100,
    'Midterm':       100,
    'Project':       100,
    'Presentation':  10,
    'Lab':           15,
    'Viva':          10,
    'Participation': 100,
}

def normalize(value, feature):
    """Convert raw mark to 0–100 scale based on university full marks."""
    full = FULL_MARKS.get(feature, 100)
    try:
        return (float(value) / full) * 100.0
    except (ValueError, TypeError, ZeroDivisionError):
        return np.nan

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
        font-size: 1.8rem; text-align: center; font-weight: bold;
        border-left: 6px solid #4caf50;}
    .prediction-medium {background: linear-gradient(135deg, #856404, #ffc107);
        color: #fff; padding: 1.5rem; border-radius: 12px;
        font-size: 1.8rem; text-align: center; font-weight: bold;
        border-left: 6px solid #ffc107;}
    .prediction-low {background: linear-gradient(135deg, #721c24, #dc3545);
        color: #fff; padding: 1.5rem; border-radius: 12px;
        font-size: 1.8rem; text-align: center; font-weight: bold;
        border-left: 6px solid #ff5252;}
    .upload-box {background: rgba(77, 166, 255, 0.15);
        padding: 2rem; border-radius: 12px;
        border: 2px dashed #4da6ff; text-align: center;
        margin: 1rem 0; color: #e0e0e0;}
    .manual-card {background: rgba(255,255,255,0.08);
        padding: 1.5rem; border-radius: 12px;
        border-left: 5px solid #4da6ff; margin: 1rem 0;}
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
        st.error(f"Model not found: {e}")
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
if 'manual_history' not in st.session_state:
    st.session_state.manual_history = []

# ============================================================
# CLO/PLO CALCULATOR  (expects 0–100 normalized inputs)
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


def has_late_columns(df):
    """Check if all late-semester columns exist in the dataframe."""
    return all(c in df.columns for c in LATE_COLS)


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("# 🎓 OBE Prediction")
st.sidebar.markdown("---")

mode = st.sidebar.radio(
    "Choose Mode",
    ["Manual Entry", "Upload CSV"],
    help="Manual = Type student info | Upload = CSV file"
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**How it works:**

**Manual Mode:**
- Enter student info
- Predict
- View result

**Upload Mode:**
- CSV upload
- All student results
""")
st.sidebar.markdown("---")

if st.session_state.user_data is not None:
    st.sidebar.success(f"{len(st.session_state.user_data)} rows loaded")

if st.session_state.manual_history:
    st.sidebar.info(f"{len(st.session_state.manual_history)} manual predictions")

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="main-header">🎓 Outcome-Based-Education Prediction System</div>',
            unsafe_allow_html=True)
st.markdown('<div class="sub-header">Type student info OR upload CSV → Get instant prediction</div>',
            unsafe_allow_html=True)
st.markdown("---")

# ============================================================
# MODE 1: MANUAL ENTRY
# ============================================================
if mode == "Manual Entry":
    st.markdown("## Manual Student Entry")
    st.info("Type student information → Predict")

    # ---------- STUDENT INFO ----------
    st.markdown("### Student Information")

    col1, col2, col3 = st.columns(3)
    with col1:
        student_id = st.text_input("🎓 Student ID *",
                                    value="S001",
                                    placeholder="Like: S001, STU-2024-01",
                                    key='man_sid')
    with col2:
        course_id = st.text_input("Course ID *",
                                   value="CSE101",
                                   placeholder="Like: CSE101, MATH201",
                                   key='man_cid')
    with col3:
        domain = st.selectbox("Domain *",
                               ["Engineering", "Basic Science", "Humanities"],
                               key='man_dom')

    # ---------- EARLY FEATURES (UNIVERSITY RANGE) ----------
    st.markdown("### Early-Semester Features")

    col1, col2 = st.columns(2)
    with col1:
        attendance = st.slider("Attendance (%)", 0.0, 100.0, 75.0,
                               step=0.1, format="%.1f", key='man_att')
        quiz = st.slider("Quiz Score (out of 20)", 0.0, 20.0, 14.0,
                         step=0.1, format="%.1f", key='man_quiz')
    with col2:
        ct = st.slider("CT Score (out of 20)", 0.0, 20.0, 13.0,
                       step=0.1, format="%.1f", key='man_ct')
        assignment = st.slider("Assignment Score (out of 100)", 0.0, 100.0, 80.0,
                               step=0.1, format="%.1f", key='man_assign')

    # ---------- OPTIONAL: LATE FEATURES (UNIVERSITY RANGE) ----------
    with st.expander("Optional: Late-Semester Features (for CLO/PLO)", expanded=False):
        st.caption("Enable this to calculate CLO/PLO — decimals allowed")
        col1, col2 = st.columns(2)
        with col1:
            midterm = st.slider("Midterm (out of 100)", 0.0, 100.0, 70.0,
                                step=0.1, format="%.1f", key='man_mid')
            project = st.slider("Project (out of 100)", 0.0, 100.0, 75.0,
                                step=0.1, format="%.1f", key='man_proj')
            presentation = st.slider("Presentation (out of 10)", 0.0, 10.0, 7.0,
                                     step=0.1, format="%.1f", key='man_pres')
        with col2:
            lab = st.slider("Lab (out of 15)", 0.0, 15.0, 11.0,
                            step=0.1, format="%.1f", key='man_lab')
            viva = st.slider("Viva (out of 10)", 0.0, 10.0, 6.5,
                             step=0.1, format="%.1f", key='man_viva')
            participation = st.slider("Participation (out of 100)", 0.0, 100.0, 80.0,
                                      step=0.1, format="%.1f", key='man_part')

        include_late = st.checkbox("Include these in CLO/PLO calculation",
                                    value=False, key='inc_late')

    # ---------- MODEL ----------
    st.markdown("### Model Selection")
    col1, col2 = st.columns([2, 1])
    with col1:
        model_choice = st.selectbox("ML Model", list(MODELS.keys()),
                                     key='man_model')
    with col2:
        st.write("")
        st.write("")
        predict_btn = st.button("Predict", type='primary',
                                 use_container_width=True)

    # ---------- PREDICT ----------
    if predict_btn:
        if not student_id.strip() or not course_id.strip():
            st.error("Student ID and Course ID are required!")
            st.stop()

        model = MODELS[model_choice]

        # ---- Normalize early features to 0–100 before prediction ----
        att_n  = normalize(attendance,  'Attendance')
        quiz_n = normalize(quiz,        'Quiz')
        ct_n   = normalize(ct,          'CT')
        asg_n  = normalize(assignment,  'Assignment')

        X = np.array([[att_n, quiz_n, ct_n, asg_n]], dtype=float)
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        classes = model.classes_

        # ---------- RESULT ----------
        st.markdown("---")
        st.markdown(f"## Prediction Result")
        st.markdown(f"**Student:** `{student_id}` | **Course:** `{course_id}` | **Domain:** `{domain}`")

        # Prediction card
        if pred == 'High':
            st.markdown(f'<div class="prediction-high">{pred} Attainment (CLO ≥ 70)</div>',
                        unsafe_allow_html=True)
        elif pred == 'Medium':
            st.markdown(f'<div class="prediction-medium">{pred} Attainment (60 ≤ CLO < 70)</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="prediction-low">{pred} Attainment (CLO < 60) — At Risk!</div>',
                        unsafe_allow_html=True)

        # Show normalized values (transparency)
        with st.expander("🔍 Normalized Inputs (0–100 scale used by model)", expanded=False):
            norm_df = pd.DataFrame({
                'Feature': ['Attendance', 'Quiz', 'CT', 'Assignment'],
                'Raw': [attendance, quiz, ct, assignment],
                'Full Marks': [FULL_MARKS[f] for f in ['Attendance', 'Quiz', 'CT', 'Assignment']],
                'Normalized (0–100)': [round(att_n, 2), round(quiz_n, 2), round(ct_n, 2), round(asg_n, 2)]
            })
            st.dataframe(norm_df, use_container_width=True, hide_index=True)

        # Confidence chart
        st.markdown("### Confidence Scores")
        prob_df = pd.DataFrame({
            'Class': classes,
            'Probability_%': [round(p * 100, 2) for p in proba]
        })
        fig = px.bar(
            prob_df, x='Class', y='Probability_%',
            color='Class', text_auto='.2f',
            color_discrete_map={'High': "#a3a728",
                                'Medium': '#ffc107',
                                'Low': "#dc6d35"}
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e0e0e0'),
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

        # ---------- CLO/PLO IF INCLUDED ----------
        if include_late:
            # Normalize late features to 0–100 before CLO/PLO
            row_data = {
                'Midterm':       normalize(midterm,       'Midterm'),
                'Project':       normalize(project,       'Project'),
                'Presentation':  normalize(presentation,  'Presentation'),
                'Lab':           normalize(lab,           'Lab'),
                'Viva':          normalize(viva,          'Viva'),
                'Participation': normalize(participation, 'Participation'),
            }
            clo_plo = compute_clo_plo_row(pd.Series(row_data))

            st.markdown("### CLO / PLO Analysis")
            col1, col2 = st.columns(2)

            with col1:
                clo_cols = ['CLO1', 'CLO2', 'CLO3', 'CLO4']
                clo_vals = [clo_plo[c] for c in clo_cols]
                fig = px.bar(
                    x=['CLO1\n(Knowledge)', 'CLO2\n(Application)',
                       'CLO3\n(Design)', 'CLO4\n(Skill)'],
                    y=clo_vals,
                    color=clo_cols,
                    text_auto='.2f',
                    title="CLO Attainment"
                )
                fig.add_hline(y=70, line_dash="dash", line_color="green")
                fig.add_hline(y=60, line_dash="dash", line_color="orange")
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#e0e0e0'),
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                plo_cols = ['PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9', 'PLO10']
                plo_vals = [clo_plo[c] for c in plo_cols]
                fig = go.Figure(data=go.Scatterpolar(
                    r=plo_vals, theta=plo_cols,
                    fill='toself', line_color='#4da6ff'
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100],
                                                color='#e0e0e0'),
                               bgcolor='rgba(0,0,0,0)'),
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#e0e0e0'),
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### CLO/PLO Values")
            clo_plo_df = pd.DataFrame({
                'Metric': ['CLO1', 'CLO2', 'CLO3', 'CLO4', 'CLO_Average',
                           'PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9', 'PLO10', 'PLO_Average'],
                'Score': [clo_plo[c] for c in
                          ['CLO1', 'CLO2', 'CLO3', 'CLO4', 'CLO_Average',
                           'PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9', 'PLO10', 'PLO_Average']]
            })
            st.dataframe(clo_plo_df, use_container_width=True, hide_index=True)

        # ---------- RECOMMENDATION ----------
        st.markdown("### Recommendation")
        if pred == 'Low':
            st.error("**Immediate intervention needed!**")
            st.markdown("""
            **Recommended Actions:**
            - Parent/guardian meeting
            - Extra tutoring sessions
            - Weekly progress monitoring
            - Focus on weak areas (Quiz, CT)
            - Peer study group
            """)
        elif pred == 'Medium':
            st.warning("**Monitor closely.**")
            st.markdown("""
            **Recommended Actions:**
            - Bi-weekly progress check
            - Additional practice materials
            - Extra consultation hours
            - Target specific weak features
            """)
        else:
            st.success("**On track!**")
            st.markdown("""
            **Recommended Actions:**
            - Continue current strategy
            - Consider advanced tasks
            - Encourage peer mentoring
            """)

        # ---------- SAVE TO HISTORY (store normalized values) ----------
        st.session_state.manual_history.append({
            'Student_ID': student_id,
            'Course_ID': course_id,
            'Domain': domain,
            'Attendance': round(attendance, 2),
            'Quiz_raw': round(quiz, 2),
            'CT_raw': round(ct, 2),
            'Assignment': round(assignment, 2),
            'Quiz_norm': round(quiz_n, 2),
            'CT_norm': round(ct_n, 2),
            'Predicted_Level': pred,
            'Confidence_%': round(proba[list(classes).index(pred)] * 100, 2)
        })

        # ---------- DOWNLOAD SINGLE ----------
        st.markdown("### 📥 Download")
        single_result = pd.DataFrame([{
            'Student_ID': student_id,
            'Course_ID': course_id,
            'Domain': domain,
            'Attendance': round(attendance, 2),
            'Quiz_raw_out_of_20': round(quiz, 2),
            'CT_raw_out_of_20': round(ct, 2),
            'Assignment': round(assignment, 2),
            'Quiz_norm_0_100': round(quiz_n, 2),
            'CT_norm_0_100': round(ct_n, 2),
            'Predicted_Level': pred,
            'Confidence_%': round(proba[list(classes).index(pred)] * 100, 2),
            'P_High_%': round(proba[list(classes).index('High')] * 100, 2) if 'High' in classes else 0,
            'P_Medium_%': round(proba[list(classes).index('Medium')] * 100, 2) if 'Medium' in classes else 0,
            'P_Low_%': round(proba[list(classes).index('Low')] * 100, 2) if 'Low' in classes else 0,
        }])
        st.download_button(
            "⬇️ Download This Prediction (CSV)",
            data=single_result.to_csv(index=False),
            file_name=f"{student_id}_{course_id}_prediction.csv",
            mime="text/csv",
            use_container_width=True
        )

    # ---------- HISTORY ----------
    if st.session_state.manual_history:
        st.markdown("---")
        st.markdown("## 📜 Prediction History")

        hist_df = pd.DataFrame(st.session_state.manual_history)
        st.dataframe(hist_df, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "⬇️ Download All History (CSV)",
                data=hist_df.to_csv(index=False),
                file_name="manual_predictions_history.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col2:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.manual_history = []
                st.rerun()

# ============================================================
# MODE 2: UPLOAD CSV
# ============================================================
elif mode == "Upload CSV":
    st.markdown("## Upload CSV File")

    if st.session_state.user_data is None:
        st.markdown("""
        <div class="upload-box">
            <h3>Click "Browse files" below</h3>
            <p>Select your CSV file from file manager</p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose CSV",
            type=['csv'],
            help="Required: Student_ID, Course_ID, Domain, Attendance, Quiz(20), CT(20), Assignment(100)",
            key='uploader'
        )

        if uploaded_file is None:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("""
                <div class="info-card">
                    <h3>Required Columns</h3>
                    <p><code>Student_ID, Course_ID, Domain</code></p>
                    <p><code>Attendance (100), Quiz (20), CT (20), Assignment (100)</code></p>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown("""
                <div class="info-card">
                    <h3>Optional Columns</h3>
                    <p><code>Midterm (100), Project (100), Presentation (10)</code></p>
                    <p><code>Lab (15), Viva (10), Participation (100)</code></p>
                </div>
                """, unsafe_allow_html=True)
            st.stop()

        try:
            user_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Cannot read: {e}")
            st.stop()

        missing = [c for c in REQUIRED_COLS if c not in user_df.columns]
        if missing:
            st.error(f"Missing: **{', '.join(missing)}**")
            st.stop()

        clean = user_df.copy()
        for col in ['Attendance', 'Quiz', 'CT', 'Assignment']:
            clean[col] = pd.to_numeric(clean[col], errors='coerce')
        # Also coerce late-semester columns if present
        for col in LATE_COLS:
            if col in clean.columns:
                clean[col] = pd.to_numeric(clean[col], errors='coerce')
        clean = clean.dropna(subset=['Attendance', 'Quiz', 'CT', 'Assignment']).reset_index(drop=True)

        # ---- Normalize all relevant columns to 0–100 ----
        for col, full in FULL_MARKS.items():
            if col in clean.columns:
                clean[col] = (clean[col] / full) * 100.0

        st.session_state.user_data = clean
        st.success(f"Loaded: {uploaded_file.name} — {len(clean)} rows (normalized to 0–100)")
        st.rerun()

    # ---------- DATA LOADED ----------
    df = st.session_state.user_data

    st.markdown("### Data Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(df))
    c2.metric("👥 Students", df['Student_ID'].nunique())
    c3.metric("Courses", df['Course_ID'].nunique())
    c4.metric("Domains", df['Domain'].nunique() if 'Domain' in df.columns else 0)

    st.info("All marks have been normalized to **0–100 scale** based on your university's full marks.")

    if has_late_columns(df):
        st.success("Late-semester columns detected → CLO/PLO will be calculated")
    else:
        st.warning("Late-semester columns (Midterm, Project, Presentation, Lab, Viva, Participation) not found → CLO/PLO cannot be calculated")

    with st.expander("👀 Preview (normalized 0–100)", expanded=False):
        st.dataframe(df.head(20), use_container_width=True)

    # ---------- STUDENT SELECTOR ----------
    st.markdown("---")
    st.markdown("## 👤 Select Student")

    students = sorted(df['Student_ID'].astype(str).unique().tolist())

    col1, col2 = st.columns([2, 1])
    with col1:
        selected = st.selectbox("Choose Student", students, key='up_sel')
    with col2:
        st.write("")
        st.write("")
        view_mode = st.radio("View", ["👤 Single", "👥 All"],
                              horizontal=True, key='up_view')

    sdf = df[df['Student_ID'].astype(str) == selected].copy()

    if view_mode == "👤 Single":
        st.markdown(f"""
        <div class="student-card">
            <h3>🎓 {selected}</h3>
            <p><b>Courses:</b> {len(sdf)} | <b>Domains:</b> {', '.join(sdf['Domain'].unique())}</p>
        </div>
        """, unsafe_allow_html=True)

        st.dataframe(
            sdf[['Course_ID', 'Domain', 'Attendance', 'Quiz', 'CT', 'Assignment']],
            use_container_width=True
        )

        model_choice = st.selectbox("ML Model", list(MODELS.keys()),
                                     key='up_single_model')

        if st.button("Predict This Student", type='primary',
                     use_container_width=True, key='up_pred_single'):
            model = MODELS[model_choice]
            X = sdf[FEATURES].to_numpy(dtype=float)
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

            late_available = has_late_columns(sdf)
            if late_available:
                clo_plo = sdf.apply(compute_clo_plo_row, axis=1)
                sdf = pd.concat([sdf, clo_plo], axis=1)

            level_priority = {'Low': 0, 'Medium': 1, 'High': 2}
            worst = min(sdf['Predicted_Level'],
                        key=lambda x: level_priority.get(x, 3))
            avg_conf = round(sdf['Confidence_%'].mean(), 2)

            st.markdown("---")
            st.markdown(f"## Results for **{selected}**")

            if worst == 'High':
                st.markdown(f'<div class="prediction-high">Overall: HIGH ({avg_conf}%)</div>',
                            unsafe_allow_html=True)
            elif worst == 'Medium':
                st.markdown(f'<div class="prediction-medium">Overall: MEDIUM ({avg_conf}%)</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="prediction-low">Overall: LOW ({avg_conf}%)</div>',
                            unsafe_allow_html=True)

            for _, row in sdf.iterrows():
                emoji = {'High': '', 'Medium': '', 'Low': '🚨'}[row['Predicted_Level']]
                color = {'High': '#28a745', 'Medium': '#ffc107', 'Low': '#dc3545'}[row['Predicted_Level']]
                st.markdown(f"""
                <div class="course-card">
                    <h4>{emoji} {row['Course_ID']} — {row['Domain']}</h4>
                    <p><b>Predicted:</b> <span style="color:{color};font-weight:bold;">{row['Predicted_Level']}</span>
                    | <b>Confidence:</b> {row['Confidence_%']}%</p>
                </div>
                """, unsafe_allow_html=True)

            fig = px.bar(
                sdf, x='Course_ID', y='Confidence_%',
                color='Predicted_Level',
                color_discrete_map={'High': '#28a745',
                                    'Medium': '#ffc107',
                                    'Low': '#dc3545'},
                text_auto='.2f'
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e0e0e0')
            )
            st.plotly_chart(fig, use_container_width=True)

            if late_available:
                st.markdown("---")
                st.markdown("## CLO / PLO Analysis")

                clo_avg_vals = {
                    'CLO1': round(sdf['CLO1'].mean(), 2),
                    'CLO2': round(sdf['CLO2'].mean(), 2),
                    'CLO3': round(sdf['CLO3'].mean(), 2),
                    'CLO4': round(sdf['CLO4'].mean(), 2),
                    'CLO_Average': round(sdf['CLO_Average'].mean(), 2),
                }
                plo_avg_vals = {
                    'PLO1': round(sdf['PLO1'].mean(), 2),
                    'PLO2': round(sdf['PLO2'].mean(), 2),
                    'PLO3': round(sdf['PLO3'].mean(), 2),
                    'PLO5': round(sdf['PLO5'].mean(), 2),
                    'PLO9': round(sdf['PLO9'].mean(), 2),
                    'PLO10': round(sdf['PLO10'].mean(), 2),
                    'PLO_Average': round(sdf['PLO_Average'].mean(), 2),
                }

                c1, c2 = st.columns(2)
                with c1:
                    clo_avg = clo_avg_vals['CLO_Average']
                    if clo_avg >= 70:
                        st.markdown(f'<div class="prediction-high">CLO Average: {clo_avg} (High)</div>',
                                    unsafe_allow_html=True)
                    elif clo_avg >= 60:
                        st.markdown(f'<div class="prediction-medium">CLO Average: {clo_avg} (Medium)</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="prediction-low">CLO Average: {clo_avg} (Low)</div>',
                                    unsafe_allow_html=True)
                with c2:
                    plo_avg = plo_avg_vals['PLO_Average']
                    if plo_avg >= 70:
                        st.markdown(f'<div class="prediction-high">PLO Average: {plo_avg} (High)</div>',
                                    unsafe_allow_html=True)
                    elif plo_avg >= 60:
                        st.markdown(f'<div class="prediction-medium">PLO Average: {plo_avg} (Medium)</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="prediction-low">PLO Average: {plo_avg} (Low)</div>',
                                    unsafe_allow_html=True)

                col1, col2 = st.columns(2)
                with col1:
                    clo_labels = ['CLO1\n(Knowledge)', 'CLO2\n(Application)',
                                  'CLO3\n(Design)', 'CLO4\n(Skill)']
                    clo_vals = [clo_avg_vals['CLO1'], clo_avg_vals['CLO2'],
                                clo_avg_vals['CLO3'], clo_avg_vals['CLO4']]
                    fig = px.bar(
                        x=clo_labels, y=clo_vals,
                        color=['CLO1', 'CLO2', 'CLO3', 'CLO4'],
                        text_auto='.2f',
                        title="CLO Attainment (Avg across courses)"
                    )
                    fig.add_hline(y=70, line_dash="dash", line_color="green")
                    fig.add_hline(y=60, line_dash="dash", line_color="orange")
                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#e0e0e0'),
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    plo_cols = ['PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9', 'PLO10']
                    plo_vals = [plo_avg_vals[c] for c in plo_cols]
                    fig = go.Figure(data=go.Scatterpolar(
                        r=plo_vals, theta=plo_cols,
                        fill='toself', line_color='#4da6ff'
                    ))
                    fig.update_layout(
                        title="PLO Attainment (Avg across courses)",
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100],
                                                    color='#e0e0e0'),
                                   bgcolor='rgba(0,0,0,0)'),
                        paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#e0e0e0'),
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown("#### Course-wise CLO/PLO Details")
                clo_plo_cols = ['Course_ID', 'CLO1', 'CLO2', 'CLO3', 'CLO4', 'CLO_Average',
                                'PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9', 'PLO10', 'PLO_Average']
                st.dataframe(
                    sdf[[c for c in clo_plo_cols if c in sdf.columns]],
                    use_container_width=True
                )

                st.markdown("#### Overall CLO/PLO Summary")
                summary_data = []
                for k, v in clo_avg_vals.items():
                    summary_data.append({'Metric': k, 'Average Score': v})
                for k, v in plo_avg_vals.items():
                    summary_data.append({'Metric': k, 'Average Score': v})
                st.dataframe(pd.DataFrame(summary_data),
                             use_container_width=True, hide_index=True)

            else:
                st.info("CLO/PLO cannot be calculated because the CSV does not contain late-semester columns (Midterm, Project, Presentation, Lab, Viva, Participation).")

            st.download_button(
                f"⬇️ Download {selected}'s Report",
                data=sdf.to_csv(index=False),
                file_name=f"{selected}_report.csv",
                mime="text/csv",
                use_container_width=True
            )

    else:
        model_choice = st.selectbox("ML Model", list(MODELS.keys()),
                                     key='up_all_model')

        if st.button("Predict All Students", type='primary',
                     use_container_width=True, key='up_pred_all'):
            model = MODELS[model_choice]
            X = df[FEATURES].to_numpy(dtype=float)
            preds = model.predict(X)
            probas = model.predict_proba(X)
            classes = model.classes_

            df['Predicted_Level'] = preds
            df['Confidence_%'] = [
                round(probas[i][list(classes).index(preds[i])] * 100, 2)
                for i in range(len(preds))
            ]

            for i, cls in enumerate(classes):
                df[f'P_{cls}_%'] = [round(p[i] * 100, 2) for p in probas]

            late_available = has_late_columns(df)
            if late_available:
                clo_plo = df.apply(compute_clo_plo_row, axis=1)
                df = pd.concat([df, clo_plo], axis=1)

            st.session_state.user_data = df

            counts = df['Predicted_Level'].value_counts()
            c1, c2, c3 = st.columns(3)
            c1.metric("High", counts.get('High', 0))
            c2.metric("Medium", counts.get('Medium', 0))
            c3.metric("Low", counts.get('Low', 0))

            summary = df.groupby('Student_ID').agg({
                'Predicted_Level': lambda x: min(x, key=lambda v: {'Low': 0, 'Medium': 1, 'High': 2}.get(v, 3)),
                'Confidence_%': 'mean',
                'Course_ID': 'count'
            }).reset_index()
            summary.columns = ['Student_ID', 'Overall_Level',
                                'Avg_Confidence', 'Total_Courses']
            summary['Avg_Confidence'] = summary['Avg_Confidence'].round(2)

            st.dataframe(summary, use_container_width=True)

            if late_available:
                st.markdown("---")
                st.markdown("## CLO/PLO Overview (All Students)")

                c1, c2 = st.columns(2)
                with c1:
                    fig = px.bar(
                        x=['CLO1', 'CLO2', 'CLO3', 'CLO4'],
                        y=[round(df[c].mean(), 2) for c in ['CLO1', 'CLO2', 'CLO3', 'CLO4']],
                        color=['CLO1', 'CLO2', 'CLO3', 'CLO4'],
                        text_auto='.2f',
                        title="Class-wide CLO Average"
                    )
                    fig.add_hline(y=70, line_dash="dash", line_color="green")
                    fig.add_hline(y=60, line_dash="dash", line_color="orange")
                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#e0e0e0'),
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with c2:
                    plo_avg_vals = [round(df[c].mean(), 2) for c in ['PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9', 'PLO10']]
                    fig = go.Figure(data=go.Scatterpolar(
                        r=plo_avg_vals,
                        theta=['PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9', 'PLO10'],
                        fill='toself', line_color='#4da6ff'
                    ))
                    fig.update_layout(
                        title="Class-wide PLO Average",
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100],
                                                    color='#e0e0e0'),
                                   bgcolor='rgba(0,0,0,0)'),
                        paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#e0e0e0'),
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown("#### CLO/PLO Detailed Table")
                clo_plo_cols_display = ['Student_ID', 'Course_ID', 'CLO1', 'CLO2', 'CLO3', 'CLO4',
                                        'CLO_Average', 'PLO1', 'PLO2', 'PLO3', 'PLO5', 'PLO9',
                                        'PLO10', 'PLO_Average']
                st.dataframe(
                    df[[c for c in clo_plo_cols_display if c in df.columns]],
                    use_container_width=True
                )
            else:
                st.info("CLO/PLO cannot be calculated — late-semester columns not found.")

            at_risk = summary[summary['Overall_Level'] == 'Low']
            if len(at_risk) > 0:
                st.error(f"**{len(at_risk)} at-risk students!**")
                st.dataframe(at_risk, use_container_width=True)
            else:
                st.success("No at-risk students!")

            st.markdown("---")
            st.subheader("Course-wise Detailed Results")
            display_cols = ['Student_ID', 'Course_ID', 'Domain',
                            'Attendance', 'Quiz', 'CT', 'Assignment',
                            'Predicted_Level', 'Confidence_%']
            if 'CLO_Average' in df.columns:
                display_cols += ['CLO_Average', 'PLO_Average']
            st.dataframe(df[display_cols], use_container_width=True)

            st.markdown("### 📥 Download Results")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.download_button(
                    "⬇️ All Results (CSV)",
                    data=df.to_csv(index=False),
                    file_name="all_students_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col2:
                st.download_button(
                    "⬇️ Student Summary (CSV)",
                    data=summary.to_csv(index=False),
                    file_name="student_summary.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col3:
                if len(at_risk) > 0:
                    st.download_button(
                        "⬇️ At-Risk Students (CSV)",
                        data=at_risk.to_csv(index=False),
                        file_name="at_risk_students.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

    if st.button("Clear Uploaded Data", use_container_width=True):
        st.session_state.user_data = None
        st.rerun()