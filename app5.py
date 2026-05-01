import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="HR Attrition Predictor", page_icon="👔", layout="centered")

st.title("👔 HR Employee Attrition Predictor")
st.markdown("Predict whether an employee will **Leave** or **Stay** in the company!")
st.markdown("---")

@st.cache_resource
def load_and_train():
    df = pd.read_csv("HR-Employee-Attrition.csv")
    df.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1, inplace=True)
    df.drop_duplicates(inplace=True)
    df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

    le = LabelEncoder()
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])

    # Store column info for input
    col_info = {
        'BusinessTravel': [0, 1, 2],
        'Department': [0, 1, 2],
        'EducationField': list(range(6)),
        'Gender': [0, 1],
        'JobRole': list(range(9)),
        'MaritalStatus': [0, 1, 2],
        'OverTime': [0, 1]
    }

    X = df.drop('Attrition', axis=1)
    y = df['Attrition']

    feature_names = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    sm = SMOTE(random_state=42)
    X_train, y_train = sm.fit_resample(X_train, y_train)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier()
    }

    trained = {}
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        trained[name] = model
        results[name] = {
            "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision": round(precision_score(y_test, y_pred) * 100, 2),
            "Recall": round(recall_score(y_test, y_pred) * 100, 2),
            "F1 Score": round(f1_score(y_test, y_pred) * 100, 2)
        }

    return trained, results, scaler, feature_names, df

trained, results, scaler, feature_names, df = load_and_train()

# Sidebar inputs
st.sidebar.header("👤 Enter Employee Details")

age = st.sidebar.slider("Age", 18, 60, 30)
daily_rate = st.sidebar.slider("Daily Rate", 100, 1500, 800)
distance = st.sidebar.slider("Distance From Home (km)", 1, 30, 5)
education = st.sidebar.selectbox("Education (1=Below College, 5=Doctor)", [1, 2, 3, 4, 5])
environment_satisfaction = st.sidebar.selectbox("Environment Satisfaction (1-4)", [1, 2, 3, 4])
hourly_rate = st.sidebar.slider("Hourly Rate", 30, 100, 60)
job_involvement = st.sidebar.selectbox("Job Involvement (1-4)", [1, 2, 3, 4])
job_level = st.sidebar.selectbox("Job Level (1-5)", [1, 2, 3, 4, 5])
job_satisfaction = st.sidebar.selectbox("Job Satisfaction (1-4)", [1, 2, 3, 4])
monthly_income = st.sidebar.slider("Monthly Income", 1000, 20000, 5000)
monthly_rate = st.sidebar.slider("Monthly Rate", 2000, 27000, 14000)
num_companies = st.sidebar.slider("Num Companies Worked", 0, 9, 2)
overtime = st.sidebar.selectbox("OverTime", ["No", "Yes"])
percent_hike = st.sidebar.slider("Percent Salary Hike", 11, 25, 15)
performance_rating = st.sidebar.selectbox("Performance Rating (1-4)", [1, 2, 3, 4])
relationship_satisfaction = st.sidebar.selectbox("Relationship Satisfaction (1-4)", [1, 2, 3, 4])
stock_option = st.sidebar.selectbox("Stock Option Level (0-3)", [0, 1, 2, 3])
total_working_years = st.sidebar.slider("Total Working Years", 0, 40, 10)
training_times = st.sidebar.slider("Training Times Last Year", 0, 6, 3)
work_life_balance = st.sidebar.selectbox("Work Life Balance (1-4)", [1, 2, 3, 4])
years_at_company = st.sidebar.slider("Years At Company", 0, 40, 5)
years_in_role = st.sidebar.slider("Years In Current Role", 0, 18, 3)
years_since_promotion = st.sidebar.slider("Years Since Last Promotion", 0, 15, 2)
years_with_manager = st.sidebar.slider("Years With Current Manager", 0, 17, 3)
business_travel = st.sidebar.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
department = st.sidebar.selectbox("Department", ["HR", "R&D", "Sales"])
education_field = st.sidebar.selectbox("Education Field", ["HR", "Life Sciences", "Marketing", "Medical", "Other", "Technical Degree"])
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
job_role = st.sidebar.selectbox("Job Role", ["Healthcare Rep", "HR", "Lab Technician", "Manager", "Manufacturing Dir", "Research Dir", "Research Scientist", "Sales Executive", "Sales Rep"])
marital_status = st.sidebar.selectbox("Marital Status", ["Divorced", "Married", "Single"])
model_choice = st.sidebar.radio("Choose Model", list(trained.keys()))

# Encode categorical
bt_map = {"Non-Travel": 0, "Travel_Frequently": 1, "Travel_Rarely": 2}
dept_map = {"HR": 0, "R&D": 1, "Sales": 2}
ef_map = {"HR": 0, "Life Sciences": 1, "Marketing": 2, "Medical": 3, "Other": 4, "Technical Degree": 5}
gender_map = {"Female": 0, "Male": 1}
jr_map = {"Healthcare Rep": 0, "HR": 1, "Lab Technician": 2, "Manager": 3, "Manufacturing Dir": 4, "Research Dir": 5, "Research Scientist": 6, "Sales Executive": 7, "Sales Rep": 8}
ms_map = {"Divorced": 0, "Married": 1, "Single": 2}
ot_map = {"No": 0, "Yes": 1}

if st.sidebar.button("🔮 Predict Attrition"):
    input_data = np.array([[age, bt_map[business_travel], daily_rate, dept_map[department],
                            distance, education, ef_map[education_field], environment_satisfaction,
                            gender_map[gender], hourly_rate, job_involvement, job_level,
                            jr_map[job_role], job_satisfaction, ms_map[marital_status],
                            monthly_income, monthly_rate, num_companies, ot_map[overtime],
                            percent_hike, performance_rating, relationship_satisfaction,
                            stock_option, total_working_years, training_times, work_life_balance,
                            years_at_company, years_in_role, years_since_promotion, years_with_manager]])

    input_scaled = scaler.transform(input_data)
    prediction = trained[model_choice].predict(input_scaled)[0]
    probability = trained[model_choice].predict_proba(input_scaled)[0]

    if prediction == 1:
        st.error(f"### ⚠️ Employee is likely to LEAVE!")
        st.error(f"Probability of Leaving: **{probability[1]*100:.1f}%**")
    else:
        st.success(f"### ✅ Employee is likely to STAY!")
        st.success(f"Probability of Staying: **{probability[0]*100:.1f}%**")

# Model Performance
st.markdown("## 📊 Model Performance Comparison")
results_df = pd.DataFrame(results).T
st.dataframe(results_df.style.highlight_max(axis=0, color='lightgreen'))

st.markdown("---")
st.markdown("Made with ❤️ using Streamlit")
