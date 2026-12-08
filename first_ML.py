#load the dataset
from sklearn.datasets import load_breast_cancer
#split them
from sklearn.model_selection import train_test_split
#algorithm selection
from sklearn.ensemble import RandomForestClassifier
#calculate accuracy
from sklearn.metrics import accuracy_score

#sklearn - python library
#datasets - module
#load_breast_cancer - funtion

#load the dataset
data = load_breast_cancer()

X = data.data # Input data
y = data.target #lables

#split the datasets 
X_train, X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)

#Train a model
model = RandomForestClassifier(random_state=42)
model.fit(X_train,y_train)

#Make a predictions
predictions = model.predict(X_test)

#Evaluate Model
accuracy = accuracy_score(y_test, predictions)

print("accuracy:",accuracy)
