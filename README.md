# 🩺 HealthMatrix: Diabetes and Heart Disease Risk Predictor

A machine learning web app that estimates the risk of **diabetes** or **heart disease** from basic health measurements. Built with Python, scikit-learn and Streamlit.

> **Educational project only.** This is not a medical tool and does not give a diagnosis. If you are worried about your health, please consult a doctor.

## Demo
<!-- Add a screenshot of your app here: ![App screenshot](screenshot.png) -->

## Features
- Two prediction tools in one app: **Diabetes** and **Heart Disease**
- Simple form inputs, with a short explanation next to every medical term
- Shows the model's accuracy on test data
- Multi-page layout with a sidebar menu (Dashboard, About, Dataset, Prediction, Settings)

## How it works
1. **Load data:** two CSV files, one for each disease.
2. **Split:** 80% of the data is used for training, 20% for testing.
3. **Train:** a Random Forest classifier is trained for each disease.
4. **Predict:** the user enters their values and the model returns "higher risk" or "lower risk".

## Results

| Model | Test accuracy | Dataset size |
|---|---|---|
| Diabetes (Random Forest) | about 79% | 119 rows |
| Heart disease (Random Forest) | about 84% | 303 rows |

## Datasets
- `Diabetes.csv`: a small sample of the Pima Indians Diabetes dataset (glucose, BMI, age, insulin and more).
- `heart_disease_data.csv`: the Cleveland heart disease dataset (age, cholesterol, chest pain type, max heart rate and more).

## Run it yourself
```bash
git clone https://github.com/Radhika-153/Healthmatrix--ml.git
cd Healthmatrix--ml
pip install -r requirements.txt
streamlit run Full_Code.py
```

## Project structure
```
Full_Code.py            # the Streamlit app (UI + model training + prediction)
Diabetes.csv            # diabetes dataset
heart_disease_data.csv  # heart disease dataset
requirements.txt        # Python libraries needed
```

## Limitations
- The datasets are **small** (especially diabetes, with only 119 rows), so the accuracy numbers can change a lot depending on how the data is split.
- The models were trained on specific groups of patients and may not work well for everyone.
- A prediction of "lower risk" does **not** mean a person is healthy. Only a medical professional can diagnose.

## Future work
- Use the full diabetes dataset (768 rows) and compare more models.
- Handle missing values (zeros in insulin and skin thickness) before training.
- Show prediction probability instead of only yes/no.
- Add charts to the Dashboard page.

## Tools
Python, pandas, scikit-learn, Streamlit, streamlit-option-menu