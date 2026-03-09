import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.impute import SimpleImputer

# 1. Load Datasets
df_mobile = pd.read_csv('train.csv')
df_heart = pd.read_csv('heart_disease_uci.csv')

# --- Preprocessing Functions ---

def preprocess_mobile(df):
    """
    Preprocessing for the Mobile Price dataset.
    This dataset is already clean, so we just separate features and target.
    """
    X = df.drop('price_range', axis=1)
    y = df['price_range']
    return X, y

def preprocess_heart(df):
    """
    Preprocessing for the Heart Disease dataset.
    Includes dropping IDs, imputing missing values, and encoding text.
    """
    # Drop identifier columns
    df_proc = df.drop(['id', 'dataset'], axis=1)
    
    # Identify numeric and categorical columns
    numeric_cols = df_proc.select_dtypes(include=['float64', 'int64']).columns.tolist()
    if 'num' in numeric_cols: numeric_cols.remove('num') # 'num' is the target
    categorical_cols = df_proc.select_dtypes(include=['object', 'bool']).columns.tolist()

    # Impute missing values
    # Median for numbers
    imputer_num = SimpleImputer(strategy='median')
    df_proc[numeric_cols] = imputer_num.fit_transform(df_proc[numeric_cols])
    
    # Most frequent (Mode) for text
    imputer_cat = SimpleImputer(strategy='most_frequent')
    df_proc[categorical_cols] = imputer_cat.fit_transform(df_proc[categorical_cols])

    # Convert text categories to numbers (One-Hot Encoding)
    df_encoded = pd.get_dummies(df_proc, columns=categorical_cols, drop_first=True)

    X = df_encoded.drop('num', axis=1)
    y = df_encoded['num']
    return X, y

# --- Main Execution & Plotting ---

def run_analysis_and_plot(X, y, dataset_name):
    # 1. Split Data (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    # 2. Build Decision Tree
    # We limit max_depth=3 so the tree graph is readable
    clf = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
    clf.fit(X_train, y_train)

    # 3. Calculate Error
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"--- {dataset_name} ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Error: {1 - accuracy:.4f}")

    # 4. Draw Decision Tree Graph
    plt.figure(figsize=(20, 10))
    plot_tree(clf, filled=True, feature_names=X.columns, 
              class_names=[str(c) for c in sorted(y.unique())], fontsize=10)
    plt.title(f'Decision Tree: {dataset_name}')
    plt.savefig(f"{dataset_name}_decision_tree.png")
    plt.show() # Displays the tree

    # 5. Draw Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(y.unique()))
    
    plt.figure(figsize=(8, 8))
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix: {dataset_name}')
    plt.savefig(f"{dataset_name}_confusion_matrix.png")
    plt.show() # Displays the matrix

# --- Run for Both Datasets ---

print("Processing Mobile Dataset...")
X_mobile, y_mobile = preprocess_mobile(df_mobile)
run_analysis_and_plot(X_mobile, y_mobile, "Mobile Price")

print("\nProcessing Heart Disease Dataset...")
X_heart, y_heart = preprocess_heart(df_heart)
run_analysis_and_plot(X_heart, y_heart, "Heart Disease")