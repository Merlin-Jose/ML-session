import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata= pd.read_csv("height_weight.csv")

X= mydata[["height"]]
y= mydata[["weight"]]

print(X)
print(y)

pt.scatter(X, y)
pt.show()
model = lm.LinearRegression()
model.fit(X, y)
print(model.predict([[160]]))