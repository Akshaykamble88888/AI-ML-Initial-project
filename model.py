import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

data = {
    "area":[500,800,1000,1200,1500],
    "price":[100000,150000,200000,250000,300000]
}

df = pd.DataFrame(data)

X = df[['area']]
y = df['price']

model = LinearRegression()
model.fit(X,y)

pickle.dump(model,open("model.pkl","wb"))

print("Model trained successfully")