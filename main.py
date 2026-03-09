from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score

iris = load_iris()

print(iris.data[:5])
print(iris.target[:5])

X = iris.data
y = iris.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

model = LinearRegression()
model.fit(X_train,y_train)

y_predit = model.predict(X_test)
print(y_predit[:5])

mse = mean_squared_error(y_test,y_predit)
print("MSE:",mse)

rsquare = r2_score(y_test,y_predit)
print("Rsquare value:",rsquare)

