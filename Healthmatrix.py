import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

#To choose weather you want to detect diabetes or heart stroke possiblity
print("------PLEASE ENTER YOUR DATA CORRECTLY----------")
print("Choose a prediction option:")
print("1: Diabetes Prediction")
print("2: Heart Disease Prediction")

#Enter your choices
choice = input("Enter your choice (1 or 2): ")

if choice == "1": #For diabetes detection
    df = pd.read_csv("Diabetes.csv")

    #Defined X and Y for diabetes detection
    X = df[["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]]
    y = df["Outcome"]

    # Train-test split Method used
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Training model
    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Model Accuracy:", accuracy)

    # User input
    print("----------ENTER YOUR DATA FOR DIABETES----------")
    Pregnancies = float(input("Pregnancies: "))
    Glucose = float(input("Glucose(50 - 200): "))
    BloodPressure = float(input("Blood Pressure(30 - 122: "))
    SkinThickness = float(input("Skin Thickness(0 - 99): "))
    Insulin = float(input("Insulin(0 - 846): "))
    BMI = float(input("BMI(14.0 - 67.0): ")) #Body Mass Index = weight (kg) / height (m)^2
    DiabetesPedigreeFunction = float(input("Diabetes Pedigree Function(0.1 - 2.5: ")) #A score based on hereditary risk of diabetes.
    Age = float(input("Age: "))

    #user input
    user_input = [[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]]
    prediction = model.predict(user_input)

    #Gives the decision on the prediction made by the model
    if prediction[0] == 1:
        print("Prediction: You are likely to have diabetes.Please consult a Doctor")
    else:
        print("Prediction: You are unlikely to have diabetes.")
        print("Eat Healthy..Stay Healthy...")
#From here the Heart Stroke prediction program starts
elif choice == "2":
    df = pd.read_csv("../Day 28 03-07-2025/heart_disease_data.csv")

    # User input
    print("-------ENTER YOUR DATA FOR HEART STROKE PREDICTION------")
    Age = int(input("Enter your age: "))
    Gender = float(input("Enter Your Gender (0 = Female, 1 = Male): "))
    Chest_Pain = float(input("Chest Pain Type (0-3): "))
    trestbps = float(input("Resting blood pressure: "))
    chol = float(input("Cholesterol level: "))
    fbs = float(input("Fasting blood sugar (0 or 1): "))
    restecg = float(input("Resting ECG results (0-2): "))
    thalach = float(input("Max heart rate achieved: "))
    exang = float(input("Exercise-induced angina (0 or 1): "))
    OldPeak = float(input("ST depression: "))
    Slope = float(input("Slope of ST segment (0-2): "))
    ca = float(input("Number of major vessels (0-3): "))
    thal = float(input("Thalassemia (1 = normal, 2 = fixed defect, 3 = reversible defect): "))

    # User inputs for heart stroke prediction
    user_input = [[Age, Gender, Chest_Pain, trestbps, chol, fbs, restecg, thalach, exang, OldPeak, Slope, ca, thal]]

    # X and Y defined
    Xdata = df.drop("target", axis=1)
    Ydata = df["target"]

    # Train-test split method used
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(Xdata, Ydata, test_size=0.2, random_state=42)

    # Model Training
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(Xtrain, Ytrain)

    # Evaluate
    prediction = rf_classifier.predict(Xtest)
    accuracy = accuracy_score(Ytest, prediction)
    print("Model Accuracy:", accuracy)

    # Predict user input
    pred = rf_classifier.predict(user_input)

    if pred[0] == 1:
        print("Risk of Heart disease! Please consult a doctor for proper medication.")
    else:
        print("Congratulations! No signs of heart disease.")

else: # this prints if the user enter any other number rather than 1 or 2
    print("Invalid choice. Please enter 1 or 2 only.")