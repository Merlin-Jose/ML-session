import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata= pd.read_csv("gym_vs_weight_loss.csv")

X= mydata[["weekly_gym_hours"]]
y= mydata[["weight_loss_kg"]]

print(X)
print(y)

pt.scatter(X, y)
pt.show()
model = lm.LinearRegression()
model.fit(X, y)
print(model.predict([[8]]))