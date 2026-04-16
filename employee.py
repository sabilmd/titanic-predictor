import streamlit as st 
import pandas as pd
import joblib

# Load models and preprocessing objects
# Note: Ensure "KNN_heart.pkl" is actually your Titanic model!
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("colums.pkl") # Kept your filename, assuming 'colums' is how you saved it

st.title("Titanic Survival Predictor")
st.markdown("Provide the following details:")

# User Inputs
age = st.slider("Age", 1, 100, 40)
sex = st.selectbox("Sex", ["m", "f"])
pclass = st.number_input("Pclass", 1, 3, 1)
sibsp = st.number_input("SibSp", 0, 8, 1)
parch = st.number_input("Parch", 0, 6, 1)
fare = st.slider("Fare", 0.0, 500.0, 40.0)
adult_male = st.selectbox("Adult Male", [0, 1])
classes = st.selectbox("Class", ["Third", "First", "Second"])
who = st.selectbox("Who", ["man", "woman", "child"])
embarked = st.selectbox("Embarked", ['S', 'C', 'Q'])
alone = st.selectbox("Alone", [1, 0])
embark_town = st.selectbox("Embark Town", ["Southampton", "Cherbourg", "Queenstown"])

if st.button("Predict"):
    # 1. Gather input data (Removed 'alive' as it is the target variable)
    input_data = {
        'age': age,
        'sex': sex,
        'pclass': pclass,
        'sibsp': sibsp,
        'parch': parch,
        'fare': fare,
        'adult_male': bool(adult_male),
        'class': classes,
        'who': who,
        'embarked': embarked,
        'alone': bool(alone),
        'embark_town': embark_town
    }
    
    input_df = pd.DataFrame([input_data])
    
    # 2. Perform One-Hot Encoding to match the format of training data
    input_df = pd.get_dummies(input_df)
   
    # 3. Add missing columns and fill with 0s (Fixed 'colums' spelling here)
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
          
    # 4. Reorder columns to exactly match what the scaler and model expect
    input_df = input_df[expected_columns]
    
    # 5. Scale the features
    scaled_input = scaler.transform(input_df)
    
    # 6. Make prediction
    prediction = model.predict(scaled_input)[0]
    
    # 7. Display Results
    # Note: In standard Titanic datasets, 1 = Survived, 0 = Dead. 
    # Swap these if your model was trained differently!
    if prediction == 0:
        st.error("Prediction: Did not survive")
    else:
        st.success("Prediction: Survived")