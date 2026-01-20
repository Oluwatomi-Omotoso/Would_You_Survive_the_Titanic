import streamlit as st
import joblib
import pandas as pd


# Load the FULL pipeline (preprocessing + model)
model_pipeline = joblib.load("./models/titanic_full_pipeline.pkl")

st.title("🚢 Would You Survive the Titanic?")
st.write("Enter your details below to find out your survival chances.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.number_input("Age", min_value=0, max_value=100, value=30)
    sibsp = st.number_input("Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)

with col2:
    parch = st.number_input("Parents/Children Aboard", min_value=0, max_value=10, value=0)
    fare = st.slider("Fare Paid (£)", min_value=0.0, max_value=500.0, value=50.0)
    embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

if st.button("Predict Survival"):
    # Create DataFrame with correct column names (must match training!)
    input_data = pd.DataFrame({
        "Pclass": [pclass],
        "Sex": [sex],
        "Age": [age],
        "Fare": [fare],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Embarked": [embarked]
    })

    # Predict using the full pipeline (handles encoding + scaling automatically!)
    prediction = model_pipeline.predict(input_data)[0]
    probability = model_pipeline.predict_proba(input_data)[0]

    # Survival result
    if prediction == 1:
        st.success("🛟 **You would likely SURVIVE!**")
    else:
        st.error("😔 **You would likely NOT survive.**")

    # Probability bar chart
    prob_df = pd.DataFrame({
        "Outcome": ["Did Not Survive", "Survived"],
        "Probability": probability
    })

    st.markdown("### Survival Probability")
    st.bar_chart(prob_df.set_index("Outcome"), use_container_width=True)

    # Show exact probabilities
    st.write(f"Chance of survival: **{probability[1]:.1%}**")
    st.write(f"Chance of not surviving: **{probability[0]:.1%}**")