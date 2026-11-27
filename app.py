
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import json

# PAGE CONFIGURATION

st.set_page_config(
    page_title="AI Salary Predictor",
    page_icon="🤖",
    layout="wide"
)

# CUSTOM CSS

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #172554;
    text-align: center;
}

.subtitle {
    color: #64748b;
    text-align: center;
    font-size: 16px;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-size: 17px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# LOAD TRAINED MODEL AND FILES

@st.cache_resource
def load_model():

    ann_model = tf.keras.models.load_model(
        "salary_ann.keras"
    )

    preprocessing = joblib.load(
        "salary_preprocessor.pkl"
    )

    with open("salary_categories.json", "r") as f:
        categories = json.load(f)

    return ann_model, preprocessing, categories


try:
    model, preprocessor, categories = load_model()

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


# HEADER

st.markdown(
    '<div class="main-title">Employee Salary Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict expected salary using Artificial Neural Networks</div>',
    unsafe_allow_html=True
)

st.write("")


# # MODEL PERFORMANCE

# st.subheader("📊 Model Performance")

# col1, col2, col3 = st.columns(3)

# col1.metric("MAE", "21,933")
# col2.metric("RMSE", "23,510")
# col3.metric("R² Score", "0.6023")

# st.divider()



# INPUT FORM

st.subheader("📝 Enter Job Information")

with st.form("salary_prediction_form"):

    col1, col2 = st.columns(2)

    # Job details
    with col1:

        st.markdown("### 👨‍💻 Job Details")

        job_title = st.selectbox(
            "Job Title",
            categories["job_title"]
        )

        experience_years = st.number_input(
            "Experience (Years)",
            min_value=0,
            max_value=100,
            value=2
        )

        education_level = st.selectbox(
            "Education Level",
            categories["education_level"]
        )

        skills_count = st.number_input(
            "Number of Skills",
            min_value=0,
            max_value=1000,
            value=5
        )

        certifications = st.number_input(
            "Number of Certifications",
            min_value=0,
            max_value=1000,
            value=2
        )

    # Company details
    with col2:

        st.markdown("### 🏢 Company Details")

        industry = st.selectbox(
            "Industry",
            categories["industry"]
        )

        company_size = st.selectbox(
            "Company Size",
            categories["company_size"]
        )

        location = st.selectbox(
            "Location",
            categories["location"]
        )

        remote_work = st.selectbox(
            "Remote Work",
            categories["remote_work"]
        )

    st.write("")

    predict_button = st.form_submit_button(
        "Predict Salary 💸"
    )



# PREDICTION


if predict_button:

    # Create input dataframe
    input_data = pd.DataFrame([{

        "job_title": job_title,

        "experience_years": experience_years,

        "education_level": education_level,

        "skills_count": skills_count,

        "industry": industry,

        "company_size": company_size,

        "location": location,

        "remote_work": remote_work,

        "certifications": certifications

    }])

    try:

        # Apply same preprocessing
        processed_data = preprocessor.transform(
            input_data
        )

        # Convert sparse matrix to dense
        if hasattr(processed_data, "toarray"):
            processed_data = processed_data.toarray()

        processed_data = np.asarray(
            processed_data,
            dtype=np.float32
        )

        # ANN prediction
        prediction = model.predict(
            processed_data,
            verbose=0
        )

        predicted_salary = float(
            np.asarray(prediction).reshape(-1)[0]
        )

        st.divider()

        st.success("Salary prediction completed!")

        st.markdown(
            "<h3 style='text-align:center;color:#172554;'>"
            "Predicted Salary"
            "</h3>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <h1 style='text-align:center;color:#16a34a;'>
                {predicted_salary:,.2f}
            </h1>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "Salary is displayed in the same units as the training dataset."
        )

        # Display submitted information
        st.subheader("📋 Input Summary")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")



# FOOTER


st.divider()

st.markdown(
    """
    <p style='text-align:center;color:gray;'>
        Built with Python | Streamlit | TensorFlow | ANN
        <br>
        Developed by <b style='color:#2563eb;'>MD Salauddin</b> © 2026
    </p>
    """,
    unsafe_allow_html=True
)