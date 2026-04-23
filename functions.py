import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

CSV_PATH = 'Lab_3/10_points.csv'
MODEL_PATH = 'Lab_3/our_model.pkl'


def predict(x):
    model = pickle.load(open(MODEL_PATH, 'rb'))
    x_array = np.array([x]).reshape(-1, 1)
    y = model.predict(x_array)
    return float(y[0][0])


def update_model(x, y):
    df = pd.read_csv(CSV_PATH)
    df.loc[len(df.index)] = [x, y]
    df.to_csv(CSV_PATH, index=False)

    df = pd.read_csv(CSV_PATH)
    X = df['x'].values.reshape(-1, 1)
    y_vals = df['y'].values.reshape(-1, 1)

    model = LinearRegression()
    model.fit(X, y_vals)

    pickle.dump(model, open(MODEL_PATH, 'wb'))
