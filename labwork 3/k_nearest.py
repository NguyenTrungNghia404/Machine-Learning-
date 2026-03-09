import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, LeaveOneOut, KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score


def load_and_clean_data():
    #dataset 1
    df_heart = pd.read_csv('heart_disease_uci.csv')
    df_heart = df_heart.drop(['id','dataset'], axis = 1, errors = 'ignore')

    num_cols = df_heart.select_dtypes(include=[np.number]).columns
    cat_cols = df_heart.select_dtypes(exclude=[np.number]).columns

    imp = SimpleImputer(strategy='mean')
    df_heart[num_cols] = imp.fit_transform(df_heart[num_cols])

    le = LabelEncoder()
    for col in cat_cols:
        df_heart[col] = df_heart[col].astype(str)
        df_heart[col] = le.fit_transform(df_heart[col])

    X_heart = df_heart.drop('num', axis=1)
    Y_heart = df_heart['num'].astype('int')
    #dataset 2
    df_mobile = pd.read_csv('test.csv')
    df_mobile = df_mobile.drop('id', axis=1, errors='ignore')

    X_mobile = df_mobile.drop('four_g', axis=1)
    Y_mobile = df_mobile['four_g']

    return[("Heart Disease UCI", X_heart, Y_heart), ("Mobile Price Classification", X_mobile, Y_mobile)]

def analyze_datasets_knn(name,X, Y):
    print(f"\nANALYZING: {name}")
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        #run KNN on raw data
    knn_raw = KNeighborsClassifier(n_neighbors=5)
    knn_raw.fit(X_train, Y_train)
    error_raw = 1 - knn_raw.score(X_test, Y_test)
    print(f"Raw Data Error (k=5): {error_raw:.2%}")

        #vary 'k
    errors = []
    k_range = range(1, 31)
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, Y_train)
        errors.append(1 - knn.score(X_test, Y_test))
    
    best_k = k_range[np.argmin(errors)]
    min_error = min(errors)
    print(f"best k: {best_k},  min error: {min_error:.2%}")

    plt.figure()
    plt.plot(k_range, errors, marker = 'o', linestyle='-')
    plt.xlabel('Number of Neighbors k')
    plt.ylabel('Classification Rate')
    plt.title(f'Effect of K on Error Rate ({name})')
    plt.savefig(f'k_effect_{name}.png')
    plt.show()

    scaler = StandardScaler()
    X_train_nrm = scaler.fit_transform(X_train)
    X_test_nrm = scaler.transform(X_test)

    knn_nrm = KNeighborsClassifier(n_neighbors=best_k)
    knn_nrm.fit(X_train_nrm, Y_train)
    error_nrm = 1 - knn_nrm.score(X_test_nrm, Y_test)
    print(f"Normalized Error (k={best_k}): {error_nrm:.2%}")
    if error_nrm < error_raw:
        print("Normalization improved performance.")
    else:
        print("Normalization did not improve performance.")
    

    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_nrm)
    X_test_pca = pca.transform(X_test_nrm)

    knn_pca = KNeighborsClassifier(n_neighbors=best_k)
    knn_pca.fit(X_train_pca, Y_train)
    error_pca = 1 - knn_pca.score(X_test_pca, Y_test)
    print(f"PCA Error ({pca.n_components_} components): {error_pca:.2%}")


    X_full_nrm = scaler.fit_transform(X)
    cv = KFold(n_splits = 10, shuffle=True, random_state=42)
    cv_scores = cross_val_score(KNeighborsClassifier(n_neighbors=best_k), X_full_nrm, Y, cv=cv)
    print(f"10-Fold CV Accuracy (k={best_k}): {1 - cv_scores.mean():.2%}")


    X_subset = X_full_nrm[:200]
    Y_subset = Y[:200]
    loo = LeaveOneOut()
    loo_scores = cross_val_score(KNeighborsClassifier(n_neighbors=best_k), X_subset, Y_subset, cv=loo)
    print(f"Leave-One-Out Error (Subset): {1 - loo_scores.mean():.2%}")


if __name__ == "__main__":
    datasets = load_and_clean_data()
    for ds_name, ds_X, ds_y in datasets:
        analyze_datasets_knn(ds_name, ds_X, ds_y)
