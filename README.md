# AI Credit Scoring & Risk Assessment System

**CodeAlpha Machine Learning Internship — Task 1: Credit Scoring Model**

An educational classification project that predicts a credit-risk label (`Good` or `Bad`) from applicant attributes. This is a learning/demo project, not a real credit approval system.

> **Dataset notice:** `data/credit_data.csv` is a synthetic demonstration dataset generated with a fixed random seed. Its labels are rule-based with noise and are not real customer records or real banking outcomes. Do not report its model scores as evidence of real-world performance. Replace it with a properly licensed, documented dataset before any serious research.


## Features
- Dataset preview, statistics, missing-value checks, and class-distribution chart
- Logistic Regression, Decision Tree, and Random Forest comparison
- Accuracy, precision, recall, F1-score, and ROC-AUC
- Confusion matrix, accuracy comparison, ROC curve, and tree feature importance when applicable
- Saved preprocessing-plus-model pipeline (Joblib)
- Streamlit dashboard and interactive risk prediction

## Technologies
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib.

## Project structure
```text
CodeAlpha_CreditScoringModel/
├── app.py                 # Streamlit UI
├── train_model.py         # trains/evaluates and saves the best pipeline
├── predict.py             # reusable inference helpers
├── data_loader.py         # CSV loading and validation
├── requirements.txt
├── README.md
├── .gitignore
├── data/credit_data.csv  # synthetic demo data
├── models/               # model artifact created after training (ignored by Git)
├── reports/               # metrics and charts generated after training (ignored by Git)
└── src/                   # preprocessing, metrics, plots
```

## Setup on Windows
Open CMD or PowerShell in the project directory.

### 1. Create a virtual environment
```bat
python -m venv venv
```

### 2. Activate it
CMD:
```bat
venv\Scripts\activate
```
PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, use CMD or follow Microsoft's execution-policy guidance for your device.

### 3. Install libraries
```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train and evaluate models
```bat
python train_model.py
```
This prints a comparison table and creates the saved pipeline under `models/` plus metric tables and plots under `reports/`. The best pipeline is selected by **Bad-class recall**, then F1, then ROC-AUC. This emphasizes finding Bad-risk examples but can increase false alarms; it is only a demonstration selection rule.

### 5. Launch the dashboard
```bat
streamlit run app.py
```
Streamlit opens a local browser tab. Use the sidebar to explore the dataset, model reports, or enter a sample applicant.

## Dataset
The bundled CSV is synthetic and includes these input columns:
- `age`: applicant age in years
- `credit_amount`: requested amount
- `loan_duration_months`: requested repayment duration
- `employment_status`: work status category
- `checking_account`: simplified checking-account status
- `savings_status`: simplified savings category
- `housing`: housing category
- `existing_credits`: count of existing credit accounts
- `loan_purpose`: stated purpose category
- `employment_duration`: employment duration group
- `credit_history`: simplified history category
- `credit_risk`: target label (`Good` or `Bad`)

For a real dataset, verify its license and source, inspect its schema, and update the form and pipeline only if the input features change. Dataset acquisition requires internet if using an external dataset; this bundled demonstration works offline.

## ML workflow
1. Read CSV and check target column.
2. Split into train/test sets with a fixed random seed and stratification.
3. Infer numeric and categorical columns.
4. Impute missing values; scale numeric fields; one-hot encode categorical fields.
5. Train three classification algorithms within pipelines to avoid preprocessing leakage.
6. Compare test metrics and choose a model by Bad-risk recall, F1, and ROC-AUC tie-breakers.
7. Save the complete pipeline so inference uses the same preprocessing.

## Metrics in plain English
- **Accuracy:** fraction of all predictions correct; can be misleading when classes are imbalanced.
- **Precision (Bad):** among predicted Bad cases, how many are truly Bad.
- **Recall (Bad):** among truly Bad cases, how many the model found; missed Bad cases are false negatives.
- **F1-score:** balance of precision and recall.
- **ROC-AUC:** how well scores rank Bad versus Good cases across thresholds; not a calibration guarantee.
- **Confusion matrix:** counts of correct and incorrect class predictions. False positives can wrongly flag a good applicant; false negatives can miss a risky case.

## GitHub submission
Create a repository named `CodeAlpha_CreditScoringModel` on GitHub (empty repository recommended). From the project folder:
```bat
git init
git add .
git commit -m "Complete CodeAlpha Credit Scoring Model"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```
Replace `YOUR_GITHUB_REPOSITORY_URL` with your repository URL, such as the HTTPS URL copied from GitHub. The `.gitignore` excludes the virtual environment, caches, generated model, and training reports; rerun training after cloning.

## Suggested screenshots
Capture these after training and running the app, then add them to a `screenshots/` folder and link them here:
- `01_home_dashboard.png` — dashboard summary
- `02_dataset_explorer.png` — data preview / distribution
- `03_model_comparison.png` — metrics table
- `04_confusion_matrix.png` — confusion matrix
- `05_prediction_form.png` — applicant inputs
- `06_prediction_result.png` — prediction output

## Limitations and responsible AI
This is synthetic educational data. Scores from it are not meaningful indicators of real-world model quality. Real credit decisions affect people and require representative data, domain validation, leakage checks, robust testing, fairness and bias auditing, privacy and security controls, explainability, and legal/regulatory compliance. Do not use this app to approve or reject loans. Sensitive attributes should not be used irresponsibly.


## Internship video script (3–5 minutes)
Hello everyone! I’m presenting my CodeAlpha Machine Learning Internship Task 1, the Credit Scoring Model.

Credit scoring is a process used to estimate the risk associated with lending money. In this project, I created a machine-learning demonstration that classifies applicants into Good Credit Risk or High Credit Risk based on example financial and personal input fields.

I chose this project because it helped me understand how classification models can be used in a practical domain and how important careful evaluation is when predictions may affect people.
For the dataset, I used a synthetic dataset included in the project. It is created for practice only and does not represent real customers or actual lending outcomes. The dataset includes features such as age, loan amount, duration, employment, savings, account status, housing, credit history, and loan purpose.
Before training, I separated the target column from the features and split the data into training and testing sets. I built preprocessing pipelines to handle missing values, scale numerical features, and encode categorical features. Keeping preprocessing inside the pipeline helps avoid data leakage from the test set.
I trained and compared Logistic Regression, Decision Tree, and Random Forest classifiers. I evaluated them using accuracy, precision, recall, F1-score, and ROC-AUC. I also generated a confusion matrix and comparison visualizations. I paid attention to recall for the Bad-risk category, while also considering precision and F1, because false positives and false negatives have different consequences.
I then saved the complete selected pipeline with Joblib. This means the Streamlit app can load the model without retraining every time it starts.
In the web application, users can explore the sample dataset, review model metrics and charts, and enter example applicant information on the prediction page. The app displays a risk category and, where available, estimated class probabilities. These are model estimates—not guarantees or financial advice.
During this project, I learned about data preprocessing, pipelines, train-test splitting, classification algorithms, evaluation metrics, model persistence, and building an interactive machine-learning app with Streamlit.
This is an educational prototype only. A real credit scoring system would require real, lawful, representative data, extensive validation, privacy and security safeguards, fairness auditing, and regulatory review. Thank you for watching!

## Beginner glossary
- **Machine Learning:** a way for a computer to learn patterns from examples.
- **Classification:** assigning an input to a category, such as Good or Bad.
- **Credit scoring:** estimating credit risk from relevant information.
- **Dataset:** a collection of rows and columns used for analysis/modeling.
- **Feature:** an input column used by a model, e.g. loan amount.
- **Target:** the outcome to predict, here `credit_risk`.
- **Training data:** examples used to fit model parameters.
- **Testing data:** held-out examples used to estimate performance.
- **Preprocessing:** preparing data (imputation, encoding, scaling) for model use.
- **Logistic Regression:** a linear model that estimates class probabilities for classification.
- **Decision Tree:** a model that uses a sequence of feature-based decisions.
- **Random Forest:** an ensemble of many decision trees whose predictions are combined.
- **Overfitting:** learning training examples too closely and generalizing poorly.
- **Accuracy:** overall proportion of predictions correct.
- **Precision:** fraction of predicted positives that are correct.
- **Recall:** fraction of actual positives found.
- **F1-score:** harmonic balance of precision and recall.
- **Confusion matrix:** table counting true/false predictions by class.
- **ROC-AUC:** ranking measure across classification thresholds.
- **Prediction probability:** estimated model probability for a class, not certainty.
- **Pipeline:** a chained object that applies preprocessing and the model consistently.

## Final submission checklist
- [ ] Create and activate the virtual environment
- [ ] Install requirements
- [ ] Run `python train_model.py` successfully
- [ ] Confirm `models/credit_scoring_model.pkl` exists
- [ ] Confirm reports and plots are generated
- [ ] Launch Streamlit and test each page
- [ ] Try both Good/Bad-like sample inputs (remember: demo data only)
- [ ] Capture screenshots and add them to README
- [ ] Review README and `.gitignore`
- [ ] Commit and push repository to GitHub
- [ ] Record internship video with synthetic-data disclaimer




## Author

*Syed Sherjil Shah* - CodeAlpha Machine Learning Intern
