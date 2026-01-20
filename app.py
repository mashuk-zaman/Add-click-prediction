# Gradio App for Social Network Ads Click Prediction

import gradio as gr
import pandas as pd
import pickle
import numpy as np

# 1. Load the trained pipeline model
with open("Social Network Ads Click Prediction.pkl", "rb") as f:
    model = pickle.load(f)

# 2. Prediction logic
def predict_purchase(gender, age, estimated_salary):
    
    # Create DataFrame with exact column names
    input_df = pd.DataFrame([[
        gender, age, estimated_salary
    ]], columns=[
        "Gender", "Age", "EstimatedSalary"
    ])
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    # Return readable output
    result = "User WILL purchase the product ✅" if prediction == 1 else "User will NOT purchase the product ❌"
    
    return f"""
Prediction Result: {result}
Purchase Probability: {probability:.2f}
"""

# 3. Define Gradio inputs
inputs = [
    gr.Radio(["Male", "Female"], label="Gender"),
    gr.Number(label="Age", value=30),
    gr.Number(label="Estimated Salary", value=50000)
]

# 4. Build interface
app = gr.Interface(
    fn=predict_purchase,
    inputs=inputs,
    outputs="text",
    title="Social Network Ads Click Prediction",
    description="Predict whether a user will purchase a product based on demographic data using a Random Forest model."
)

# 5. Launch app
app.launch(share=True)
