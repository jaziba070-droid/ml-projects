import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load the data
iris = load_iris()

# Turn it into a table
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target_names[iris.target]

print(df.head())
print(df["species"].value_counts())
print(df.describe())

# Draw a chart
for name in iris.target_names:
    group = df[df["species"] == name]
    plt.scatter(group["petal length (cm)"], group["petal width (cm)"], label=name)

plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.legend()
plt.show()