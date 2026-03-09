import pandas as pd
df1 = pd.read_csv('data.csv')
df2 = pd.read_csv('Student_Performance_Dataset.csv')

def check_data_issues(df,name):
    print(df.shape)
    
    print(df.dtypes)
    
    print(df.isnull().sum())
   
    print(df.duplicated().sum())
    
    print(df.select_dtypes(include=['object']).columns.tolist())
    
    print(df.describe())

check_data_issues(df1,'data.csv')
check_data_issues(df2, 'Student_Performance_Dataset.csv')
