import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib



df = pd.read_csv('asl_landmarks_final.csv')

labelColumn =df.iloc[:, -1].values 

zColumns = [col for col in df.columns if 'z' in col]
featureDf = df.drop(columns=zColumns + ['label'])
featureArray = featureDf.values 

normalisedFeature = []

for row in featureArray:

    xWrist = row[0]
    yWrist = row[1]

    newRow = []

    for i in range(0, 42, 2):
        newRow.append(row[i] - xWrist)
        newRow.append(row[i+1] - yWrist)

    normalisedFeature.append(newRow)


normalisedFeature = np.array(normalisedFeature)

xTrain, xTest, yTrain, yTest = train_test_split(normalisedFeature, labelColumn, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(xTrain, yTrain) 

prediction = model.predict(xTest)
accuracy = accuracy_score(yTest, prediction)

print(f"Accuracy: {accuracy*100:.2f}%")

joblib.dump(model, 'sign_language_model.pkl')


