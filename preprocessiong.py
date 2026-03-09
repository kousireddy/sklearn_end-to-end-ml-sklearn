from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

data=load_iris()

X=data.data
y=data.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

scaler=StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

# print(X_train_scaled)
# print(X_test_scaled)

#simple imputer

imputer = SimpleImputer(strategy="mean")
X=imputer.fit_transform(X)
# print(X)

label_encoder =LabelEncoder()
data["column_name"]=label_encoder.fit_transform(data["column_name"])

#pipeline

pipeline_concept=Pipeline([
    ("scaler",StandardScaler()),
    ("model",LogisticRegression())
])
# Pipeline.fit(X_train,y_train)
# Pipeline.score(X_test,y_test)


#randomforest
random_forest =RandomForestClassifier()
random_forest.fit(X_train,y_train)
random_forest.score(X_test,y_test)


#model tuning
param_grid={
    "n_estimators":[50,100,200],
    "max_depth":[None,5,10]
}

grid=GridSearchCV(RandomForestClassifier(),param_grid,cv=5)
grid.fit(X_train,y_train)
print("Best parameters:",grid.best_params_)
print("Best score:",grid.best_score_)