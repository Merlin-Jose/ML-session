import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata= pd.read_csv("study_hours_vs_scores.csv")

X= mydata[ ["no_of_hours"] ]
y= mydata[ ["score"] ]

print(X)
print(y)

pt.scatter(X, y)
pt.show()
model = lm.LinearRegression()
model.fit(X, y)
print(model.predict([[8]]))