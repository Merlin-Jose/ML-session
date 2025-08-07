import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata= pd.read_csv("gasoline.csv")

X= mydata[["ltr"]]
y= mydata[["prc"]]

print(X)
print(y)

pt.scatter(X, y)
pt.show()
model = lm.LinearRegression()
model.fit(X, y)
print(model.predict([[4.5]]))