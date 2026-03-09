import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def run_kmeans_experiment(X, dataset_name):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    inertias = []
    silhouettes = []
    k_range = range(2,11)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        kmeans.fit(X_scaled)

        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X_scaled, kmeans.labels_))

    fig,(ax1, ax2) = plt.subplots(1,2,figsize=(12,5))

    ax1.plot(k_range, inertias, 'bo-')
    ax1.set_title(f'{dataset_name}: Elbow Method')
    ax1.set_xlabel('k')
    ax1.set_ylabel('Inertia')

    ax2.plot(k_range, silhouettes, 'bo-')
    ax2.set_title(f'{dataset_name} : Silhouette score')
    ax2.set_xlabel('k')
    ax2.set_ylabel('Score')

    plt.tight_layout()
    plt.savefig(f'{dataset_name}.png')
    plt.show()

    best_k = k_range[np.argmax(silhouettes)]
    print(f"Best k for {dataset_name}: {best_k}\n")

df_diab = pd.read_csv('diabetic_data.csv')
cols_diab = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications', 'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses']
X_diab = df_diab[cols_diab].sample(n=5000, random_state=42)

df_student = pd.read_csv('student-por.csv', sep=';')
cols_student = [
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences'
]

for c in cols_student:
    df_student[c] = pd.to_numeric(df_student[c], errors = 'coerce')
X_student = df_student[cols_student].dropna()


run_kmeans_experiment(X_diab, "Diabetes Dataset")
run_kmeans_experiment(X_student, "Student Performance Dataset")





