import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def calculate_quality(X, name, k=2):
    print(f"--- Calculating Quality for {name} (k={k}) ---")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    
    sil = silhouette_score(X_scaled, labels)
    
    db = davies_bouldin_score(X_scaled, labels)
    
    ch = calinski_harabasz_score(X_scaled, labels)
    
    return {
        "Dataset": name,
        "k": k,
        "Silhouette Score (High is better)": round(sil, 4),
        "Davies-Bouldin (Low is better)": round(db, 4),
        "Calinski-Harabasz (High is better)": round(ch, 4)
    }

results = []


try:
    df_diab = pd.read_csv('diabetic_data.csv')
    cols_diab = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 
                 'num_medications', 'number_outpatient', 'number_emergency', 
                 'number_inpatient', 'number_diagnoses']
    for c in cols_diab:
        df_diab[c] = pd.to_numeric(df_diab[c], errors='coerce')
    
    X_diab = df_diab[cols_diab].dropna()
    
    if len(X_diab) > 5000:
        X_diab = X_diab.sample(n=5000, random_state=42)
        
    results.append(calculate_quality(X_diab, "Diabetic Data", k=2))
except Exception as e:
    print(f"Error diabetic: {e}")

try:
    df_stud = pd.read_csv('student-por.csv', sep=';')
    cols_stud = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 
                 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 
                 'absences', 'G1', 'G2', 'G3']
    for c in cols_stud:
        df_stud[c] = pd.to_numeric(df_stud[c], errors='coerce')
    X_stud = df_stud[cols_stud].dropna()
    
    results.append(calculate_quality(X_stud, "Student Performance", k=2))
except Exception as e:
    print(f"Error student: {e}")

df_results = pd.DataFrame(results)
print("\n=== CLUSTERING QUALITY RESULTS ===")
print(df_results.to_string(index=False))