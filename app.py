
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Page configuration
st.set_page_config(
    page_title="Airline Passenger Predictor",
    page_icon="✈️",
    layout="centered"
)

st.title("✈️ Airline Passenger Prediction")
st.write("Year vs Passenger Prediction using Linear Regression")

# Fabricated sample dataset
data = {
    "Year": [
        2015, 2016, 2017, 2018, 2019,
        2020, 2021, 2022, 2023, 2024
    ],
    "Passengers": [
        50, 55, 58, 65, 70,
        35, 48, 75, 85, 95
    ]
}

df = pd.DataFrame(data)

# Display dataset
st.subheader("1. Sample Dataset")
st.dataframe(df, use_container_width=True)

# Prepare data
X = df[["Year"]]
y = df["Passengers"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Generate predictions
df["Predicted"] = model.predict(X)

st.subheader("2. Linear Regression Graph")

fig, ax = plt.subplots()

ax.scatter(
    df["Year"],
    df["Passengers"],
    label="Actual Passengers"
)

ax.plot(
    df["Year"],
    df["Predicted"],
    label="Regression Line"
)

ax.set_xlabel("Year")
ax.set_ylabel("Passengers (Millions)")
ax.set_title("Year vs Airline Passengers")
ax.legend()
ax.grid(True)

st.pyplot(fig)

# Model information
st.subheader("3. Model Information")

st.write("Slope:", round(model.coef_[0], 2))
st.write("Intercept:", round(model.intercept_, 2))

# Future prediction
st.subheader("4. Predict Future Passengers")

year = st.number_input(
    "Enter Prediction Year",
    min_value=2025,
    max_value=2050,
    value=2025
)

if st.button("Predict Passengers"):
    prediction = model.predict(
        pd.DataFrame({"Year": [year]})
    )

    st.success(
        f"Predicted Passengers in {year}: "
        f"{prediction[0]:.2f} Million"
    )

st.caption(
    "Note: This project uses fabricated data "
    "for educational demonstration only."
)
