"""

Messy HR Analytics Dataset


"""

#Importing Libraries --

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import RobustScaler ,label_binarize
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier 
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression,RidgeClassifier
from sklearn.metrics import f1_score ,ConfusionMatrixDisplay, classification_report ,roc_auc_score ,roc_curve ,confusion_matrix
import joblib
#Load Data --

df_=pd.read_csv(r"E:\Rev-DataScience\AI-ML\MLProjects_Structured_Data\HR.csv",encoding='latin')

#Info
print(df_.head(5))
print(df_.shape) #3150 x 39
print(df_.dtypes)
print(df_.isnull().sum())

# ExitDate , TerminationDescription
print(df_.memory_usage(deep=True))

for col in df_.columns:
    if df_[col].dtype == 'object':
       # df_[col]=df_[col].astype('category')
        df_[col]= df_[col].fillna(df_[col].mode()[0])


for col in df_.columns:
    if df_[col].dtype =='int64':
        df_[col]=df_[col].astype('int8')
        df_[col]=df_[col].fillna(df_[col].median())

for col in df_.columns:
    if df_[col].dtype == 'float64':
        df_[col]=df_[col].astype('float32')
        df_[col]=df_[col].fillna(df_[col].median())

#Check Null Values
print(df_.isnull().sum().sum())

numerical=[]

for col in df_.columns:
    if df_[col].dtype in ['int64','int8','float64','float32']:
        numerical.append(col)


#============================================
# Outliers
#============================================

def find_outliers(series):
    Q1= series.quantile(0.25)
    Q3= series.quantile(0.75)
    IQR= Q3 - Q1
    lower= Q1 - 1.5 * IQR
    upper= Q3 + 1.5 * IQR

    return series[(series < lower) | (series > upper)]

for col in numerical:
    print(f"Outliers in {col}\n= {find_outliers(df_[col]).shape[0]}") 
    print('-----------------------------')
    plt.boxplot(df_[col])
    plt.title(f"Outliers in {col}")
    plt.show()
    

#========================================
#  EDA + Relations 
#======================================== 

print(df_['EmployeeStatus'].unique())

print(df_['EmployeeStatus'].value_counts())

#Mapping The target 
df_['EmployeeStatus']=df_['EmployeeStatus'].map({'Active':1,'Future Start':2,'Voluntarily Terminated':3,'Leave of Absence':0,'Terminated for Cause':4})
df_['EmployeeStatus']=df_['EmployeeStatus'].astype('int8')

df_=df_.drop(['Unnamed: 0','FirstName','LastName','Supervisor','ADEmail','LocationCode','Employee ID','Trainer'],axis=1)

for col in df_.columns:
    if df_[col].dtype == 'object' or str(df_[col].dtype).startswith('category'):
        print(f'Relation with {col} :\n{df_.groupby(col)['EmployeeStatus'].mean()}')
        print('------------------------------')
        
        plt.figure(figsize=(10,6))
        sns.barplot(x=col,y='EmployeeStatus',data=df_)
        plt.title(f'Relation of {col} with Employee Status')
        plt.show()
    else:
        sns.scatterplot(data=df_,x=col,y='EmployeeStatus')
        plt.title(f"Relations Target with {col}")
        plt.show()

        

plt.figure(figsize=(8,5))
sns.countplot(x='EmployeeStatus',data=df_,color='blue')
plt.title("Distribution of Employee Status")
plt.show()


"""
Overview Insights :-

shape =>
-- Rows = 3150 , columns = 39
Empty Values =>
-- there are null values in  ExitDate , TerminationDescription
Outliers =>
-- there are outliers in one column = Current Employee Rating and keep it 

## Action 
-- Deleting not useful columns :
'Unnamed: 0','FirstName','LastName','Supervisor','ADEmail','LocationCode','Employee ID','Trainer'

-- filled null values with mode 
-- How many times repeted the target in differents columns

EmployeeStatus Encoding:
0 = Leave of Absence
1 = Active
2 = Future Start
3 = Voluntarily Terminated
4 = Terminated for Cause

-- Relation between columns and the target 

"""




#==============================================
# Encoding --
#==============================================

df=df_.copy()

df=pd.get_dummies(df,drop_first=True)
df=df.dropna(subset='EmployeeStatus')

#Check Null Values

print(df.isnull().sum().sum())
 
df_R=df.copy()

x=df_R.drop('EmployeeStatus',axis=1).values
y=df_R['EmployeeStatus'].values

#===============================================
# Scaling + Split
#===============================================
scaler=RobustScaler()
x_scaled=scaler.fit_transform(x)

x_train,x_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2,random_state=42)

#===============================================
# Features Selection 
#===============================================


select=RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1)
select.fit(x_train,y_train)

df_R=df_R.drop('EmployeeStatus',axis=1)

importances=pd.Series(select.feature_importances_ , index=df_R.columns ).sort_values(ascending=False)
features=importances.head(5).index.to_list()

#Visualization of Top Features
plt.figure(figsize=(10,7))
sns.barplot(x=importances.values[:5],y=importances.index[:5])
plt.title("Visualization of Top features")
plt.show()

#===============================================
# Choosing Model
#===============================================

x=df[features].values
y=df['EmployeeStatus'].values


scaler=RobustScaler()
x_scaled=scaler.fit_transform(x)

x_train,x_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2,random_state=42)

models={
    'Logistic':LogisticRegression(max_iter=200 ),
    'XGboost':XGBClassifier(),
    'Gradient':GradientBoostingClassifier(random_state=42),
    'Forest':RandomForestClassifier(random_state=42),
    'Tree':DecisionTreeClassifier(max_depth=5,random_state=42),
    'Ridge':RidgeClassifier(random_state=42),
    'LightGBM':LGBMClassifier(random_state=42),
    'SVM':SVC(kernel='rbf',gamma='scale',random_state=42),
  #  'catBoost': CatBoostClassifier(random_state=42)

}

results=[]

for name ,model in models.items():
    model.fit(x_train,y_train)
    pred=model.predict(x_test)
    
    f1 = f1_score(y_test, pred, average='weighted')  # weighted for multi-class
    report = classification_report(y_test, pred, output_dict=True)  # dict not string
    
    results.append({
        'Model': name,
        'F1 Score': round(f1, 4),
        'Accuracy': round(report['accuracy'], 4)
    })


results_df = pd.DataFrame(results).sort_values(by='F1 Score', ascending=False)
print(results_df)

#The best Model is logistic

model=LogisticRegression(max_iter=200,random_state=42)
model.fit(x_train,y_train)
accuracy=model.score(x_test,y_test)
y_pred=model.predict(x_test)
y_prob=model.predict_proba(x_test)[:,1]
f1=f1_score(y_test,y_pred,average='weighted')


#Visualization of true data
plt.scatter(x_scaled[:,0],x_scaled[:,1],c=y,cmap='coolwarm')
plt.title("Visualization Of True Data")
plt.show()

#Visualization of Roc curve

classes = np.unique(y_test)

if len(classes) == 2:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
    plt.plot([0,1],[0,1],'k--')
    plt.title("ROC Curve - Binary Classification")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.show()

else:
    y_test_bin = label_binarize(y_test, classes=classes)
    y_prob = model.predict_proba(x_test)

    plt.figure(figsize=(8,6))
    for i in range(len(classes)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        auc = roc_auc_score(y_test_bin[:, i], y_prob[:, i])
        plt.plot(fpr, tpr, label=f'Class {classes[i]} (AUC = {auc:.2f})')

    plt.plot([0,1],[0,1],'k--')
    plt.title("ROC Curve - Multi-class (One-vs-Rest)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.show()



#Visualization of confusion matrix

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
fig, ax = plt.subplots(figsize=(8,6))
disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
plt.title('Confusion Matrix - Multiclass')
plt.show()

print(classification_report(y_test, y_pred))

#Saving --

joblib.dump(model,'Model.pkl')
joblib.dump(scaler,'scaler.pkl')

print("Saved")