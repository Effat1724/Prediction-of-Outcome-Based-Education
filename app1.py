import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.base import clone

st.set_page_config(page_title="OBE Prediction", page_icon="🎓", layout="wide")

st.markdown("""
<style>
    .main-header {font-size: 2.2rem; font-weight: bold; color: #1f77b4; text-align: center; padding: 1rem 0;}
    .prediction-high {background: #d4edda; color: #155724; padding: 1.5rem; border-radius: 10px; font-size: 1.5rem; text-align: center; font-weight: bold;}
    .prediction-medium {background: #fff3cd; color: #856404; padding: 1.5rem; border-radius: 10px; font-size: 1.5rem; text-align: center; font-weight: bold;}
    .prediction-low {background: #f8d7da; color: #721c24; padding: 1.5rem; border-radius: 10px; font-size: 1.5rem; text-align: center; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    try:
        return joblib.load('models/dt.pkl'), joblib.load('models/rf.pkl'), joblib.load('models/svm.pkl')
    except FileNotFoundError:
        st.error("⚠️ Models not found! Run `python train_models.py` first.")
        st.stop()

@st.cache_data
def load_data():
    try:
        return pd.read_csv('data/student_data_with_target.csv')
    except FileNotFoundError:
        st.error("⚠️ Data not found! Run `python generate_data.py` first.")
        st.stop()

dt_model, rf_model, svm_model = load_models()
df = load_data()
MODELS = {'Decision Tree': dt_model, 'Random Forest': rf_model, 'SVM': svm_model}
FEATURES = ['Attendance', 'Quiz', 'CT', 'Assignment']

st.sidebar.markdown("# 🎓 OBE Prediction")
st.sidebar.markdown("---")
page = st.sidebar.radio("📍 Navigate",
    ["🏠 Dashboard", "📤 Upload Data", "🔮 Prediction",
     "📊 CLO/PLO Analytics", "🔄 Cross-Domain", "📈 Model Comparison", "📄 Reports"])

# ---------------- DASHBOARD ----------------
if page == "🏠 Dashboard":
    st.markdown('<div class="main-header">🏠 Dashboard</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Students", df['Student_ID'].nunique())
    c2.metric("📚 Courses", df['Course_ID'].nunique())
    c3.metric("📝 Records", len(df))
    c4.metric("🌐 Domains", df['Domain'].nunique())
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Attainment Distribution")
        dist = df['Attainment_Level'].value_counts()
        fig = px.pie(values=dist.values, names=dist.index, hole=0.4,
                     color=dist.index,
                     color_discrete_map={'High': '#28a745', 'Medium': '#ffc107', 'Low': '#dc3545'})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("🌐 Domain-wise Records")
        dom_dist = df['Domain'].value_counts()
        fig = px.bar(x=dom_dist.index, y=dom_dist.values, color=dom_dist.index,
                     color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("📋 Sample Data")
    st.dataframe(df.head(10), use_container_width=True)

# ---------------- UPLOAD ----------------
elif page == "📤 Upload Data":
    st.markdown('<div class="main-header">📤 Upload Data</div>', unsafe_allow_html=True)
    st.info("Upload CSV with columns: Student_ID, Course_ID, Domain, Attendance, Quiz, CT, Assignment, Midterm, Project, Presentation, Lab, Viva, Participation")
    f = st.file_uploader("Choose CSV", type=['csv'])
    if f is not None:
        user_df = pd.read_csv(f)
        st.success(f"✅ {len(user_df)} records uploaded")
        st.dataframe(user_df.head(20), use_container_width=True)
    st.download_button("⬇️ Sample Template", data=df.head(5).to_csv(index=False),
                       file_name="sample_template.csv", mime="text/csv")

# ---------------- PREDICTION ----------------
elif page == "🔮 Prediction":
    st.markdown('<div class="main-header">🔮 Attainment Prediction</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        attendance = st.slider("📅 Attendance (%)", 0, 100, 75)
        quiz = st.slider("📝 Quiz Score", 0, 100, 70)
    with col2:
        ct = st.slider("📋 CT Score", 0, 100, 65)
        assignment = st.slider("📚 Assignment", 0, 100, 80)
    model_choice = st.selectbox("🤖 Model", list(MODELS.keys()))
    if st.button("🚀 Predict", use_container_width=True):
        model = MODELS[model_choice]
        X_input = np.array([[attendance, quiz, ct, assignment]])
        pred = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0]
        classes = model.classes_
        if pred == 'High':
            st.markdown('<div class="prediction-high">✅ HIGH (CLO ≥ 70)</div>', unsafe_allow_html=True)
        elif pred == 'Medium':
            st.markdown('<div class="prediction-medium">⚠️ MEDIUM (60 ≤ CLO < 70)</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="prediction-low">🚨 LOW (CLO < 60) — At Risk!</div>', unsafe_allow_html=True)
        prob_df = pd.DataFrame({'Class': classes, 'Probability': proba})
        fig = px.bar(prob_df, x='Class', y='Probability', color='Class', text_auto='.2%',
                     color_discrete_map={'High': '#28a745', 'Medium': '#ffc107', 'Low': '#dc3545'})
        st.plotly_chart(fig, use_container_width=True)
        if pred == 'Low':
            st.error("🚨 Immediate intervention needed!")
        elif pred == 'Medium':
            st.warning("⚠️ Monitor closely.")
        else:
            st.success("✅ On track!")

# ---------------- CLO/PLO ----------------
elif page == "📊 CLO/PLO Analytics":
    st.markdown('<div class="main-header">📊 CLO / PLO Analytics</div>', unsafe_allow_html=True)
    sid = st.selectbox("👤 Student", df['Student_ID'].unique()[:50])
    sdf = df[df['Student_ID'] == sid]
    if len(sdf) > 0:
        avg = sdf[['CLO1','CLO2','CLO3','CLO4','CLO_Average','PLO1','PLO2','PLO3','PLO5','PLO9','PLO10','PLO_Average']].mean()
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("📚 CLO Attainment")
            clo_df = pd.DataFrame({'CLO': ['CLO1','CLO2','CLO3','CLO4'],
                                   'Score': [avg['CLO1'], avg['CLO2'], avg['CLO3'], avg['CLO4']]})
            fig = px.bar(clo_df, x='CLO', y='Score', color='CLO', text_auto='.1f')
            fig.add_hline(y=70, line_dash="dash", line_color="green")
            fig.add_hline(y=60, line_dash="dash", line_color="orange")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.subheader("🎯 PLO Radar")
            plo_vals = [avg['PLO1'], avg['PLO2'], avg['PLO3'], avg['PLO5'], avg['PLO9'], avg['PLO10']]
            plo_names = ['PLO1','PLO2','PLO3','PLO5','PLO9','PLO10']
            fig = go.Figure(data=go.Scatterpolar(r=plo_vals, theta=plo_names, fill='toself'))
            fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])))
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sdf[['Course_ID','Domain','CLO_Average','Attainment_Level']], use_container_width=True)

# ---------------- CROSS-DOMAIN ----------------
elif page == "🔄 Cross-Domain":
    st.markdown('<div class="main-header">🔄 Cross-Domain Generalization</div>', unsafe_allow_html=True)
    domains = df['Domain'].unique().tolist()
    model_choice = st.selectbox("🤖 Model", list(MODELS.keys()))
    model = MODELS[model_choice]
    matrix = []
    for train_dom in domains:
        row = []
        tdf = df[df['Domain'] == train_dom]
        temp = clone(model)
        temp.fit(tdf[FEATURES].values, tdf['Attainment_Level'].values)
        for test_dom in domains:
            tedf = df[df['Domain'] == test_dom]
            acc = accuracy_score(tedf['Attainment_Level'].values,
                                 temp.predict(tedf[FEATURES].values)) * 100
            row.append(round(acc, 2))
        matrix.append(row)
    mdf = pd.DataFrame(matrix, index=domains, columns=domains)
    fig = px.imshow(mdf, text_auto=True, aspect='auto', color_continuous_scale='Blues')
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("📈 Pooled vs Within-Domain")
    X_all = df[FEATURES].values
    y_all = df['Attainment_Level'].values
    pooled = clone(model)
    pooled.fit(X_all, y_all)
    comp = []
    for dom in domains:
        ddf = df[df['Domain'] == dom]
        w = clone(model)
        w.fit(ddf[FEATURES].values, ddf['Attainment_Level'].values)
        comp.append({'Domain': dom,
                     'Within': round(accuracy_score(ddf['Attainment_Level'].values, w.predict(ddf[FEATURES].values))*100, 2),
                     'Pooled': round(accuracy_score(ddf['Attainment_Level'].values, pooled.predict(ddf[FEATURES].values))*100, 2)})
    cdf = pd.DataFrame(comp)
    fig = px.bar(cdf, x='Domain', y=['Within','Pooled'], barmode='group', text_auto='.1f')
    st.plotly_chart(fig, use_container_width=True)

# ---------------- MODEL COMPARISON ----------------
elif page == "📈 Model Comparison":
    st.markdown('<div class="main-header">📈 Model Comparison</div>', unsafe_allow_html=True)
    X = df[FEATURES].values
    y = df['Attainment_Level'].values
    groups = df['Student_ID'].values
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, te = next(gss.split(X, y, groups))
    X_tr, X_te = X[tr], X[te]
    y_tr, y_te = y[tr], y[te]
    results = []
    for name, model in MODELS.items():
        yp = model.predict(X_te)
        results.append({'Model': name,
                        'Accuracy': round(accuracy_score(y_te, yp)*100, 2),
                        'Precision': round(precision_score(y_te, yp, average='macro', zero_division=0)*100, 2),
                        'Recall': round(recall_score(y_te, yp, average='macro', zero_division=0)*100, 2),
                        'F1': round(f1_score(y_te, yp, average='macro', zero_division=0)*100, 2)})
    rdf = pd.DataFrame(results)
    st.dataframe(rdf, use_container_width=True)
    fig = px.bar(rdf, x='Model', y=['Accuracy','Precision','Recall','F1'], barmode='group', text_auto='.1f')
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("🔲 Confusion Matrices")
    cols = st.columns(3)
    for i, (name, model) in enumerate(MODELS.items()):
        with cols[i]:
            cm = confusion_matrix(y_te, model.predict(X_te), labels=['Low','Medium','High'])
            fig = px.imshow(cm, text_auto=True, aspect='auto',
                            x=['Low','Medium','High'], y=['Low','Medium','High'],
                            color_continuous_scale='Blues', title=name)
            st.plotly_chart(fig, use_container_width=True)
    st.subheader("🎯 Per-Class Recall")
    rec_data = []
    for name, model in MODELS.items():
        r = recall_score(y_te, model.predict(X_te), average=None,
                         labels=['Low','Medium','High'], zero_division=0)
        rec_data.append({'Model': name, 'Low': round(r[0]*100, 1),
                         'Medium': round(r[1]*100, 1), 'High': round(r[2]*100, 1)})
    st.dataframe(pd.DataFrame(rec_data), use_container_width=True)
    st.subheader("🌟 Feature Importance")
    c1, c2 = st.columns(2)
    with c1:
        imp = dt_model.feature_importances_
        st.plotly_chart(px.bar(x=FEATURES, y=imp, title="Decision Tree", text_auto='.3f'), use_container_width=True)
    with c2:
        imp = rf_model.feature_importances_
        st.plotly_chart(px.bar(x=FEATURES, y=imp, title="Random Forest", text_auto='.3f'), use_container_width=True)

# ---------------- REPORTS ----------------
elif page == "📄 Reports":
    st.markdown('<div class="main-header">📄 Reports & Export</div>', unsafe_allow_html=True)
    X_all = df[FEATURES].values
    df['Predicted'] = svm_model.predict(X_all)
    at_risk = df[df['Predicted'] == 'Low'][['Student_ID','Course_ID','Domain','Attendance','Quiz','CT','Assignment','CLO_Average','Attainment_Level']]
    st.warning(f"⚠️ {len(at_risk)} at-risk records")
    st.dataframe(at_risk.head(50), use_container_width=True)
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Full Dataset", data=df.to_csv(index=False),
                       file_name="obe_full.csv", mime="text/csv", use_container_width=True)
    c2.download_button("⬇️ At-Risk", data=at_risk.to_csv(index=False),
                       file_name="at_risk.csv", mime="text/csv", use_container_width=True)
    c3.download_button("⬇️ CLO/PLO Report",
                       data=df[['Student_ID','Course_ID','Domain','CLO1','CLO2','CLO3','CLO4','CLO_Average',
                                'PLO1','PLO2','PLO3','PLO5','PLO9','PLO10','PLO_Average','Attainment_Level']].to_csv(index=False),
                       file_name="clo_plo.csv", mime="text/csv", use_container_width=True)
