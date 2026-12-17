import streamlit as st
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
model = KNeighborsClassifier(n_neighbors=3)
model.fit(iris.data, iris.target)

st.title("🌸 Iris Flower Identifier")

sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 6.0)
sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 2.9)
petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.5)
petal_width = st.slider("Petal width (cm)", 0.1, 2.5, 1.5)

if st.button("Predict"):
    flower = [[sepal_length, sepal_width, petal_length, petal_width]]
    result = model.predict(flower)
    st.success(f"This flower is: {iris.target_names[result[0]]}")
    