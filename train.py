from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Load the data
iris = load_iris()
X = iris.data
y = iris.target

# 2. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Create and train the model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# 4. Test it
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# 5. Predict a new flower
new_flower = [[6.5, 3.0, 5.5, 2.0]]
result = model.predict(new_flower)
print("This flower is:", iris.target_names[result[0]])