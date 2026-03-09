import pandas as pd
import numpy as np

def most_correlated_couples(df, name):
    num_df = df.select_dtypes(include=['int64', 'float64'])
    corr_matrix = num_df.corr()
    corr_matrix.values[np.diag_indices_from(corr_matrix.values)] = 0
    max_corr = corr_matrix.abs().max().max()
    pair = corr_matrix.stack().idxmax()
    top_pairs = corr_matrix.abs().stack().sort_values(ascending=False)
    
    print(top_pairs.head(10))
    print(pair)
    print(corr_matrix.loc[pair[0], pair[1]])

df1 = pd.read_csv('data.csv')
df2 = pd.read_csv('Student_Performance_Dataset.csv')
most_correlated_couples(df1, 'Dataset 1')
most_correlated_couples(df2, 'Dataset 2')