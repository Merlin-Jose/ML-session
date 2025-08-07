import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata= pd.read_csv("experience_salary_500k.csv")

X= mydata[["years_of_experience"]]
y= mydata[["salary"]]

print(X)
print(y)

pt.scatter(X, y)
pt.show()
model = lm.LinearRegression()
model.fit(X, y)
print(model.predict([[10]]))