
import pandas as pd
import pickle
import gradio as gr

with open("titanic_model.pkl", "rb") as file:
    model = pickle.load(file)

def predict_survival(pclass, sex, age, fare):
    prediction = model.predict([[pclass, sex, age, fare]])

    if prediction[0] == 1:
        return "Survived!"
    else:
        return "Not Survived."

app = gr.Interface(
    fn=predict_survival,
    inputs=[
        gr.Dropdown([1, 2, 3], label="Passenger Class"),
        gr.Radio([0, 1], label="Gender (0=Male, 1=Female)"),
        gr.Number(label="Age"),
        gr.Number(label="Fare")
    ],
    outputs="text",
    title="Titanic Survival Prediction"
)

app.launch()
