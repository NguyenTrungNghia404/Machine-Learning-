import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

#load and preprocess datasets
df_mobile = pd.read_csv('train.csv')
X_mobile = df_mobile.drop('price_range', axis=1)
Y_mobile = df_mobile['price_range']

df_heart = pd.read_csv('heart_disease_uci.csv')
df_heart = df_heart.drop(['id', 'dataset'], axis=1)

num_cols = df_heart.select_dtypes(include=['int64', 'float64']).columns
imputer_num = SimpleImputer(strategy = 'median')
df_heart[num_cols] = imputer_num.fit_transform(df_heart[num_cols])

cat_cols = df_heart.select_dtypes(include=['object']).columns
imputer_cat = SimpleImputer(strategy='most_frequent')
df_heart[cat_cols] = imputer_cat.fit_transform(df_heart[cat_cols])

df_heart_encoded = pd.get_dummies(df_heart, columns=cat_cols, drop_first=True)

X_heart = df_heart_encoded.drop('num', axis=1)
Y_heart = df_heart_encoded['num']

def run_models(X,Y, dataset_name):
    #devide datasets into training and testing sets
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state=42, test_size=0.2)

    #build and train decision tree models
    clf = DecisionTreeClassifier(criterion= 'entropy', max_depth=3, random_state=42)
    clf.fit(X_train, Y_train)

    #error classification
    Y_pred = clf.predict(X_test)
    accuracy = accuracy_score(Y_test, Y_pred)
    print(f"Error: {1 - accuracy:.4f}")

    #DT Graph
    plt.figure(figsize=(20,10))
    plot_tree(clf, filled=True, feature_names=X.columns, class_names=[str(c) for c in sorted(Y.unique())], fontsize=10)
    plt.savefig(f"{dataset_name}_decision_tree.png")
    plt.show()


run_models(X_mobile, Y_mobile, "Mobile Price")
run_models(X_heart, Y_heart, "Heart Disease")




