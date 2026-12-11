import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_resource
def train_diabetes_model():
    df = load_data("Diabetes.csv").drop_duplicates().copy()

    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[zero_cols]=df[zero_cols].mask(df[zero_cols]==0)

    X= df[["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]]
    y=df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    recall=recall_score(y_test, y_pred)
    return model, X.columns.tolist(), accuracy, recall

@st.cache_resource
def train_heart_model():
    df = load_data("heart_disease_data.csv").drop_duplicates().copy()
    X=df.drop("target",axis=1)
    y=df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    return model, X.columns.tolist(), accuracy, recall


with st.sidebar:
    selected = option_menu("Admin Panel",
                           ["Dashboard", "About Us", "Dataset", "Prediction", "Settings"],
                           menu_icon= "cast",
                           icons=["house", "people", "pen", "circle", "gear"],
                           orientation="vertical",
                           default_index=0)

if selected == "Dashboard":
    st.header("HealthMatrix Dashboard")
    _, _, d_acc, d_rec = train_diabetes_model()
    _, _, h_acc, h_rec = train_heart_model()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Diabetes Model")
        st.metric("Accuracy", f"{d_acc * 100:.2f}%")
        st.metric("Recall (Sensitivity)", f"{d_rec * 100:.2f}%")
    with col2:
        st.subheader("Heart Disease Model")
        st.metric("Accuracy", f"{h_acc * 100:.2f}%")
        st.metric("Recall (Sensitivity)", f"{h_rec * 100:.2f}%")

if selected == "About Us":
    st.header("About Us – HealthMatrix")
    st.write("""
    HealthMatrix is an innovative health monitoring platform designed to detect early signs of heart disease 
    and diabetes with high accuracy. Our goal is to empower individuals with actionable insights about their 
    health before it's too late.

    With HealthMatrix, users can:
    - Input basic health parameters  
    - Get predictions about heart disease or diabetes risk  
    - Receive guidance on lifestyle changes  

    Our mission is to make healthcare more proactive than reactive.
        """)

if selected == "Dataset":
    df = load_data("heart_disease_data.csv")
    df1 = load_data("Diabetes.csv")
    st.subheader("Heart Disease Dataset")
    st.dataframe(df)
    st.subheader("Diabetes Dataset")
    st.dataframe(df1)

if selected == "Prediction":
    st.header("Prediction Panel")
    st.subheader("Choose a Prediction Type:")
    option = st.radio("Select", ["Diabetes Prediction", "Heart Disease Prediction"])

    default_age = max(18, int(st.session_state.get("age", 30)))
    default_gender_idx = 1 if st.session_state.get("gender")=="Male" else 0

    if option == "Diabetes Prediction":
        model, cols, accuracy, recall = train_diabetes_model()

        st.write(f"**Model Accuracy**: {accuracy * 100:.2f}% | **Recall:** {recall * 100:.2f}%")
        st.caption("Disclaimer: Educational screening tool only, not a medical diagnosis.")

        st.subheader("Enter your medical information:")

        st.info("**Pregnancies**: Number of times the patient has been pregnant.")
        Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, step=1)


        st.info("**Glucose**: Plasma glucose concentration after 2 hours in an oral glucose tolerance test.")
        Glucose = st.number_input("Glucose (50 - 200)", 50.0, 200.0)


        st.info("**Blood Pressure**: Diastolic blood pressure measured in mm Hg.")
        BloodPressure = st.number_input("Blood Pressure (30 - 122)", 30.0, 122.0)

        st.info("**Skin Thickness**: Thickness of the triceps skinfold in mm (used to estimate body fat).")
        SkinThickness = st.number_input("Skin Thickness (0 - 99)", 0.0, 99.0)

        st.info("**Insulin**: 2-hour serum insulin level in micro units per milliliter (μU/ml).")
        Insulin = st.number_input("Insulin (0 - 846)", 0.0, 846.0)

        st.info("**BMI (Body Mass Index)**: A measure of body fat based on weight and height.")
        BMI = st.number_input("BMI (14.0 - 67.0)", 14.0, 67.0)

        st.info("**Diabetes Pedigree Function**: A function which scores likelihood of diabetes based on family history.")
        DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function (0.1 - 2.5)", 0.1, 2.5)

        st.info("**Age**: Patient’s age in years.")
        Age = st.number_input("Age", min_value=18, max_value=120, value=default_age, step=1)

        if st.button("Predict Diabetes"):
            user_input = pd.DataFrame([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
                           BMI, DiabetesPedigreeFunction, Age]], columns=cols)
            prediction = model.predict(user_input)[0]
            risk_prob=model.predict_proba(user_input)[0][1]*100

            if prediction== 1:
                st.error(f"You are likely to have diabetes ({risk_prob:.1f}% risk). Please consult a doctor.")
            else:
                st.success(f"You are unlikely to have diabetes ({risk_prob:.1f}% risk). Eat healthy, stay healthy!")

    elif option == "Heart Disease Prediction":
        model, cols, accuracy, recall = train_heart_model()

        st.write(f"**Model Accuracy:** {accuracy * 100:.2f}% | **Recall:** {recall * 100:.2f}%")
        st.caption("Disclaimer: Educational screening tool only, not a medical diagnosis.")

        st.subheader("Enter your medical information:")

        st.info("**Age**: Age of the patient in years.")
        Age = st.number_input("Age", 18, 120, value=default_age, step=1)

        st.info("**Gender**: 0 for Female, 1 for Male.")
        Gender = st.selectbox("Gender", ["Female", "Male"], index=default_gender_idx)

        st.info(
            "**Chest Pain Type (cp)**: 0 = typical angina, 1 = atypical angina, 2 = non-anginal pain, 3 = asymptomatic.")
        Chest_Pain = st.number_input("Chest Pain Type (0-3)", 0, 3, value=0, step=1)

        st.info("**Resting Blood Pressure (trestbps)**: Blood pressure (in mm Hg) while at rest.")
        trestbps = st.number_input("Resting Blood Pressure", 80.0, 200.0, value=120.0)

        st.info("**Cholesterol (chol)**: Serum cholesterol in mg/dl.")
        chol = st.number_input("Cholesterol", 100.0, 600.0, value=200.0)

        st.info("**Fasting Blood Sugar (fbs)**: 1 if fasting blood sugar > 120 mg/dl, else 0.")
        fbs = st.radio("Fasting Blood Sugar > 120 mg/dl", [0, 1])

        st.info("**Resting ECG (restecg)**: 0 = normal, 1 = ST-T wave abnormality, 2 = left ventricular hypertrophy.")
        restecg = st.slider("Resting ECG Results (0-2)", 0, 2)

        st.info("**Maximum Heart Rate (thalach)**: Maximum heart rate achieved during exercise.")
        thalach = st.number_input("Maximum Heart Rate Achieved", 70.0, 210.0, value=150.0)

        st.info("**Exercise Induced Angina (exang)**: 1 = Yes, 0 = No.")
        exang = st.radio("Exercise Induced Angina", [0, 1])

        st.info("**OldPeak**: ST depression induced by exercise relative to rest.")
        OldPeak = st.number_input("ST Depression", 0.0, 6.0, value=1.0)

        st.info("**Slope**: Slope of the peak exercise ST segment (0 = upsloping, 1 = flat, 2 = downsloping).")
        Slope = st.slider("Slope of ST Segment (0-2)", 0, 2)

        # FIX: Slider range updated to match heart_disease_data.csv (0-4 and 0-3)
        st.info("**ca**: Number of major vessels (0–4) colored by fluoroscopy.")
        ca = st.slider("Number of Major Vessels (0-4)", 0, 4, value=0)

        st.info("**thal (Thalassemia)**: 0 = unknown, 1 = normal, 2 = fixed defect, 3 = reversible defect.")
        thal = st.slider("Thalassemia (0-3)", 0, 3, value=2)
        # Convert gender to numeric
        gender_val = 0 if Gender == "Female" else 1

        if st.button("Predict Heart Disease"):
            user_input = pd.DataFrame([[
                Age, gender_val, Chest_Pain, trestbps, chol, fbs,
                restecg, thalach, exang, OldPeak, Slope, ca, thal
            ]], columns=cols)

            pred = model.predict(user_input)[0]
            risk_prob = model.predict_proba(user_input)[0][1] * 100
            if pred == 1:
                st.error(f"Risk of heart disease detected ({risk_prob:.1f}% risk)! Please consult a cardiologist.")
            else:
                st.success(f"No signs of heart disease ({risk_prob:.1f}% risk). Keep maintaining a healthy lifestyle.")
if selected == "Settings":
    st.header("Settings")
    st.subheader("User Profile")

    gender_options = ["Prefer not to say", "Female", "Male", "Other"]
    saved_gender = st.session_state.get("gender", "Prefer not to say")
    gender_idx = gender_options.index(saved_gender) if saved_gender in gender_options else 0

    name = st.text_input("Full Name", value=st.session_state.get("name", ""))
    email = st.text_input("Email", value=st.session_state.get("email", ""))
    age = st.number_input("Age", min_value=1, max_value=120, value=st.session_state.get("age", 30), step=1)
    gender = st.selectbox("Gender", gender_options, index=gender_idx)
    history = st.text_area("Medical History (if any)", value=st.session_state.get("history", ""))

    if st.button("Update Profile"):
        # FIX: Persist values in session_state so Prediction tab can reuse Age & Gender
        st.session_state.update({
            "name": name, "email": email, "age": age, "gender": gender, "history": history
        })
        st.success("Profile updated successfully!")
        st.markdown(
            f"**Name:** {name}  \n**Email:** {email}  \n**Age:** {age}  \n**Gender:** {gender}  \n**History:** {history}")