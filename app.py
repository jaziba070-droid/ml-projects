from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier

# Train the model
iris = load_iris()
model = KNeighborsClassifier(n_neighbors=3)
model.fit(iris.data, iris.target)

print("--- Iris Flower Identifier ---")

# Ask the user for measurements
sepal_length = float(input("Sepal length (cm): "))
sepal_width = float(input("Sepal width (cm): "))
petal_length = float(input("Petal length (cm): "))
petal_width = float(input("Petal width (cm): "))

# Predict
flower = [[sepal_length, sepal_width, petal_length, petal_width]]
result = model.predict(flower)
print("This flower is:", iris.target_names[result[0]])