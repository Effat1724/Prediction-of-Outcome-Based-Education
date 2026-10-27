import pandas as pd
import numpy as np
import os

np.random.seed(42)

DOMAINS = {
    'Engineering': ['CSE101', 'CSE102', 'EEE101', 'EEE102', 'ECE101'],
    'Basic Science': ['MATH101', 'MATH102', 'PHY101', 'PHY102', 'CHEM101'],
    'Humanities': ['HUM101', 'HUM102', 'QA101', 'IEM101', 'IEM102']
}

def generate_student_data(n_students=500, records_per_student=40):
    rows = []
    student_ids = [f"S{i:04d}" for i in range(1, n_students + 1)]
    
    for sid in student_ids:
        ability = np.random.normal(65, 15)
        ability = np.clip(ability, 30, 95)
        
        for _ in range(records_per_student):
            domain = np.random.choice(list(DOMAINS.keys()))
            course = np.random.choice(DOMAINS[domain])
            
            attendance = np.clip(np.random.normal(ability + 5, 10), 0, 100)
            quiz = np.clip(np.random.normal(ability, 12), 0, 100)
            ct = np.clip(np.random.normal(ability - 2, 12), 0, 100)
            assignment = np.clip(np.random.normal(ability + 3, 10), 0, 100)
            
            midterm = np.clip(np.random.normal(ability, 10), 0, 100)
            project = np.clip(np.random.normal(ability + 2, 8), 0, 100)
            presentation = np.clip(np.random.normal(ability + 1, 9), 0, 100)
            lab = np.clip(np.random.normal(ability + 3, 8), 0, 100)
            viva = np.clip(np.random.normal(ability, 10), 0, 100)
            participation = np.clip(np.random.normal(ability + 5, 9), 0, 100)
            
            rows.append({
                'Student_ID': sid,
                'Course_ID': course,
                'Domain': domain,
                'Attendance': round(attendance, 2),
                'Quiz': round(quiz, 2),
                'CT': round(ct, 2),
                'Assignment': round(assignment, 2),
                'Midterm': round(midterm, 2),
                'Project': round(project, 2),
                'Presentation': round(presentation, 2),
                'Lab': round(lab, 2),
                'Viva': round(viva, 2),
                'Participation': round(participation, 2),
            })
    
    return pd.DataFrame(rows)

if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    df = generate_student_data()
    df.to_csv('data/student_data.csv', index=False)
    print(f"✅ Generated {len(df)} records → data/student_data.csv")
