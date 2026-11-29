🎓 University Admission Predictor Dashboard
This project is an interactive Machine Learning dashboard built to predict a student's chances of university admission based on various academic parameters like GRE Score, TOEFL Score, CGPA, University Rating, and Research Experience.

🚀 Project Overview
Developed during my AI/ML Internship at iTechBrain (Brainybeam Technology Pvt. Ltd.), this tool uses historical admission data to train a Linear Regression model and provides real-time predictions through a Streamlit web interface.

🛠️ Tech Stack
Language: Python

Web Framework: Streamlit

Data Manipulation: Pandas, NumPy

Machine Learning: Scikit-Learn (Linear Regression)

Data Visualization: Matplotlib, Seaborn

⚙️ Key Features
Interactive Dashboard: Easy-to-use sidebar navigation.

Data Overview: Instantly preview uploaded CSV data, check missing values, and view statistical summaries.

Visualizations: Generates correlation heatmaps, histograms, and bar charts to understand data distributions.

Model Training: Allows users to train the model with a custom test-size ratio and view evaluation metrics (MAE, MSE, RMSE, R²).

Real-time Prediction: Users can input their own scores to predict their admission chances instantly.

💻 How to Run Locally
Clone the repository:
git clone https://github.com/chavdasumit701-del/university-admission-predictor.git

Install dependencies:
pip install streamlit pandas numpy matplotlib seaborn scikit-learn

Run the application:
streamlit run admission_dashboard.py
