import pandas as pd
import numpy as np
import joblib
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, GridSearchCV, GroupShuffleSplit
from sklearn.metrics import accuracy_score

df = pd.read_csv('data/student_data.csv')

def compute_clo_plo(row):
    midterm = row['Midterm']
    project = row['Project']
    presentation = row['Presentation']
    lab = row['Lab']
    viva = row['Viva']
    participation = row['Participation']
    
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
        'CLO1': clo1, 'CLO2': clo2, 'CLO3': clo3, 'CLO4': clo4,
        'CLO_Average': clo_avg,
        'PLO1': plo1, 'PLO2': plo2, 'PLO3': plo3,
        'PLO5': plo5, 'PLO9': plo9, 'PLO10': plo10,
        'PLO_Average': plo_avg,
        'Attainment_Level': level
    })

print("🔧 Computing CLO/PLO...")
clo_plo_df = df.apply(compute_clo_plo, axis=1)
df = pd.concat([df, clo_plo_df], axis=1)
df.to_csv('data/student_data_with_target.csv', index=False)

FEATURES = ['Attendance', 'Quiz', 'CT', 'Assignment']
TARGET = 'Attainment_Level'

X = df[FEATURES].to_numpy(dtype=float)
y = df[TARGET].to_numpy(dtype=object)
groups = df['Student_ID'].to_numpy(dtype=object)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

X_train = np.asarray(X[train_idx], dtype=float)
X_test = np.asarray(X[test_idx], dtype=float)
y_train = np.asarray(y[train_idx])
y_test = np.asarray(y[test_idx])
groups_train = np.asarray(groups[train_idx])

print(f"📊 Train: {len(X_train)}, Test: {len(X_test)}")

os.makedirs('models', exist_ok=True)

# ============ Decision Tree ============
print("\n🌳 Training Decision Tree...")
dt_gs = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    {'criterion': ['gini', 'entropy'], 'max_depth': [10, 20, 30, None], 'min_samples_split': [2, 5, 10]},
    cv=GroupKFold(n_splits=5), scoring='accuracy', n_jobs=-1
)
dt_gs.fit(X_train, y_train, groups=groups_train)
print(f"   Best: {dt_gs.best_params_}")
print(f"   Test Acc: {accuracy_score(y_test, dt_gs.best_estimator_.predict(X_test))*100:.2f}%")
joblib.dump(dt_gs.best_estimator_, 'models/dt.pkl')

# ============ Random Forest ============
print("\n🌲 Training Random Forest...")
rf_gs = GridSearchCV(
    RandomForestClassifier(random_state=42),
    {'n_estimators': [100, 200], 'max_depth': [10, 20], 'min_samples_split': [2, 5]},
    cv=GroupKFold(n_splits=5), scoring='accuracy', n_jobs=-1
)
rf_gs.fit(X_train, y_train, groups=groups_train)
print(f"   Best: {rf_gs.best_params_}")
print(f"   Test Acc: {accuracy_score(y_test, rf_gs.best_estimator_.predict(X_test))*100:.2f}%")
joblib.dump(rf_gs.best_estimator_, 'models/rf.pkl')

# ============ SVM (Paper Exact: linear, C=1) ============
print("\n⚡ Training SVM (paper exact: kernel=linear, C=1)...")
svm_model = SVC(kernel='linear', C=1, probability=True, random_state=42)
svm_model.fit(X_train, y_train)
print(f"   Test Acc: {accuracy_score(y_test, svm_model.predict(X_test))*100:.2f}%")
joblib.dump(svm_model, 'models/svm.pkl')

print("\n✅ All models trained & saved to models/")
