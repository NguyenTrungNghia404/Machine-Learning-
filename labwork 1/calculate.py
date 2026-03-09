import pandas as pd
df1 = pd.read_csv('data.csv')
df2 = pd.read_csv('Student_Performance_Dataset.csv')

num_df1 = df1.select_dtypes(include=['int64', 'float64'])
num_df2 = df2.select_dtypes(include=['int64', 'float64'])

print(num_df1.mean())
print(num_df1.var())
print(num_df1.cov())
print(num_df1.corr())

print(num_df2.mean())
print(num_df2.var())    
print(num_df2.cov())
print(num_df2.corr())


