from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split,cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

data=load_iris()
X=data.data
y=data.target

X=X[y!=2]
y=y[y!=2]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

model=LogisticRegression()
model.fit(X_train,y_train)

pred=model.predict(X_test)
print(pred)

model1=KNeighborsClassifier(n_neighbors=3)
model1.fit(X_train,y_train)
pred1=model1.predict(X_test)
print(pred1)

accuracy1=accuracy_score(y_test,pred)
print("accuracy1:",accuracy1)
accuracy2=accuracy_score(y_test,pred1)
print("accuracy2:",accuracy2)

#confusion matrix
confusionmatrix1=confusion_matrix(y_test,pred)
print("confusionmatrix1",confusionmatrix1)
confusionmatrix2=confusion_matrix(y_test,pred1)
print("confusionmatrix2",confusionmatrix2)

print(classification_report(y_test,pred))

#overfitting means more trained data
#underfitting

score=cross_val_predict(model,X,y,cv=5)
print("cross_validation:",score.mean())