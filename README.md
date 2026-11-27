# 💼 Employee Salary Prediction System Using Artificial Neural Networks (ANN)

Predicting Employee Salaries Using Deep Learning

An end-to-end Machine Learning and Deep Learning project that predicts employee salaries based on job-related, educational, skill-based, and company-related information.

Built using Python, TensorFlow, Artificial Neural Networks (ANN), and Streamlit, this project was trained on a dataset containing 250,000+ employee records and deployed through an interactive web application.

🚀 Project Overview

Salary estimation is an important part of workforce planning, recruitment, and compensation analysis.

This project uses an Artificial Neural Network (ANN) to learn patterns from employee and company data and estimate salaries based on user-provided information.

Users can enter employee details through a simple Streamlit interface and receive an estimated salary prediction.

🎯 Project Objectives

Build a salary prediction model using Artificial Neural Networks.

Train the model on 250,000+ employee records.

Understand relationships between employee characteristics and salary.

Apply data preprocessing and feature engineering.

Develop an interactive web application using Streamlit.

Deploy a trained deep learning model for real-time predictions.

📊 Dataset Information

The model was trained using 250,000+ employee records.

Features Used

Feature

Description

job_title

Employee job designation

experience_years

Years of experience

education_level

Educational qualification

skills_count

Number of skills

industry

Industry category

company_size

Company size

location

Job location

remote_work

Remote work status

certifications

Number of certifications

Target Variable: salary

🧠 Model Development

The project uses an Artificial Neural Network (ANN), a deep learning architecture that learns complex relationships between input features and a numerical target variable.

Model Development Workflow

Dataset loading and exploration

Data cleaning and preprocessing

Handling numerical and categorical features

Feature encoding and scaling

Train-test splitting

ANN model development

Model training and validation

Model evaluation

Model saving and integration

Streamlit application development

Neural Network Configuration

Framework: TensorFlow / Keras

Model: Artificial Neural Network

Task: Regression

Optimizer: Adam

Loss Function: Mean Squared Error (MSE)

Evaluation Metrics: MAE, MSE, RMSE and R² Score

🛠️ Technologies Used

Python

Pandas

NumPy

Scikit-learn

TensorFlow

Keras

Streamlit

Matplotlib

Seaborn

Joblib / Pickle (for saving preprocessing objects, where applicable)

🖥️ Application Features

Interactive employee information form

Job title selection

Experience selection

Education level selection

Industry and company size selection

Location and remote work information

Skills and certifications inputs

One-click salary prediction

Instant predicted salary display

📈 Model Performance

The previously reported evaluation results:

Evaluation Metric

Result

MAE

21,933

RMSE

23,510

R² Score

0.6023

These are previously reported results; verify that they correspond to the final model trained on the 250,000+ records before publishing.

⚙️ Installation and Setup

1. Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the Project Directory

cd Employee-Salary-Prediction

3. Create a Virtual Environment

python -m venv venv

4. Activate the Environment

Windows:

venv\Scripts\activate

5. Install Dependencies

pip install -r requirements.txt

6. Run the Application

streamlit run app.py

