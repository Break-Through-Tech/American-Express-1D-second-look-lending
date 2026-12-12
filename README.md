# American-Express-1D-second-look-lending


### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                                     |
|------------------|---------------|--------------------------------------------------------------------------        |
| Melinda Li       | @melindaahli  | Data aggregation, LightGBM Model Development, Frontend                           |
| Grace Chiu       | @grchiu6      | Exploratory data analysis (EDA), LightGBM Model Development                      |
| Arhaan Parikh    | @parikh24     | Exploratory data analysis (EDA), Logistic Regression Model Development, Frontend |
| Atai Zheenbekov  | @ataizh       | Feature Engineering, Normalizing Data, Random Forest Model Development           |
| Rachel Dayts     | @racheldayts  | Data Cleaning, Logistic Regression Model Development, Documentation              |
| Steve Yang       | @syang1290    | Normalizing Data, Random Forest Model Development, Frontend                      |
| Shuzana Rahman   | @Shuzana2405  | Feature Engineering, LightGBM Model Development                                  |

---

## 🎯 **Project Highlights**

- Developed a two-stage machine learning lending system using Logistic Regression, Random Forest, and LightGBM to identify creditworthy applicants overlooked by traditional lending approaches.
- Processed and analyzed over 1 million loan applications, incorporating feature engineering, hyperparameter optimization, and probability calibration to improve default-risk assessment.
- Designed an interactive frontend to demonstrate the lending decision process, visualize predicted default probabilities, and communicate personalized lending outcomes.
- Implemented risk-based decision policies and second-look evaluation strategies to balance financial risk, profitability, and equitable access to credit.
- Achieved overall ROC-AUC scores of 0.7594, 0.7710, and 0.7705 for Logistic Regression, Random Forest, and LightGBM, respectively, with thin-file ROC-AUC scores of 0.708 for Random Forest and 0.7705 for LightGBM on rejected thin-file applicants.
---

## 👩🏽‍💻 **Setup and Installation**

**Clone the repository by running in terminal:** 

git clone https://github.com/Break-Through-Tech/American-Express-1D-second-look-lending.git

**Install dependencies by running in terminal:** 

pip install -r requirements.txt

**How to access the datasets:**

1. Go into Challenge-Project-Overview.md
2. Go to drive link with data
3. Download zip file and unzip it
4. Move files into project directory, making sure to only have folders "test" and "train" inside the data folder

**Quick start: run the app (no data download needed)**

The app reads only `app_data/` and the model files in `models/artifacts/`, both committed, so after installing the dependencies:

```
streamlit run app.py
```

**Rebuild everything from the raw data**

Only needed to retrain the models or change what the app shows. With the data in `data/train` and `data/test` (see above), run from the repository root:

1. `python run_pipeline.py`: clean the data and build the features (`data/features/`)
2. `python models/logistic_baseline.py`: the baseline (stage 1) model and its holdout predictions
3. `python models/train_second_look_random_forest.py`: the random forest second look
4. `python models/compare_all_applicant_models.py`: LightGBM and random forest trained on all applicants
5. `python models/build_app_data.py`: package the results into `app_data/` for the app

Then commit `app_data/` and the changed files in `models/artifacts/` so everyone sees the new results.

Notes:

- `python models/evaluate_test.py` scores the test file once and needs `solution.csv`, which is not in the repo.
- `models/train_second_look_lightgbm.py` reads `data/predictions/logistic_labeled_predictions.csv`, which no script writes yet. Until it does, the app shows the LightGBM second look only if its scores are already in `app_data/`.

---

## 🏗️ **Project Overview**

As part of the Break Through Tech AI Program, our team partnered with American Express to develop a two-stage machine learning lending system designed to identify creditworthy applicants who may be overlooked by traditional lending approaches, particularly those with limited credit histories (thin-file applicants). Our approach utilizes Logistic Regression for initial default-risk assessment, followed by a second-look evaluation using Random Forest or LightGBM. The project encompasses data preprocessing, exploratory data analysis, feature engineering, model optimization, probability calibration, business policy evaluation, and the development of an interactive frontend to demonstrate the lending decision process. By leveraging machine learning to identify additional lending opportunities, our project aims to expand access to credit while helping financial institutions balance profitability, risk management, and financial inclusion.

---

## 📊 **Data Exploration**

- **Dataset:** Synthetic consumer lending data provided by American Express, containing approximately 1.2 million loan applications in CSV format
- **Data Characteristics:** Numerical and categorical features representing applicant financial profiles, credit histories, borrowing behavior, and loan repayment outcomes.
- **Exploratory Data Analysis (EDA):** Examined feature distributions, missing values, correlations, default rates, and differences between applicant segments.
- **Key Insights:** Approximately 30% of applicants were classified as thin-file, highlighting the importance of evaluating model performance and lending decisions across different credit history groups.
- **Challenges:** Addressed incomplete credit histories, class imbalance, and the trade-offs between predictive performance, lending profitability, and financial inclusion.

---

## 🧠 **Model Development**

- **Models Used:** Logistic Regression for initial risk assessment, followed by Random Forest or LightGBM for second-look evaluation.

- **Feature Selection:** Engineered financial and credit-related features while excluding segment-identifying features from Logistic Regression.

- **Hyperparameter Tuning:** Optimized model configurations and evaluated probability calibration techniques.

- **Training Setup:** Chronological split of 69.6% training, 13% calibration/validation, and 17.4% holdout testing to prevent data leakage.

- **Evaluation Metrics:** ROC-AUC, PR-AUC, LogLoss, Brier Score, approval rates, default rates, profitability, and financial inclusion.

- **Model Performance:** Initial Logistic Regression baseline ROC-AUC of 0.7594, with Random Forest and LightGBM achieving validation ROC-AUC scores of 0.7710 and 0.7705, respectively.

---

## 📈 **Results & Key Findings**

- Logistic Regression achieved a baseline ROC-AUC of 0.7594.

- Random Forest and LightGBM achieved overall validation ROC-AUC scores of 0.7710 and 0.7705, respectively.

- Random Forest achieved a thin-file ROC-AUC of 0.708, while LightGBM achieved 0.7705 on rejected thin-file applicants.

- Second-look models demonstrate potential to recover creditworthy applicants while balancing financial inclusion, profitability, and lending risk.

---

## 🚀 **Next Steps**

- **Fairness Evaluation:** Investigate whether the models reduce disparities between thin-file and established-credit applicants without introducing new biases.

- **Generalizability Evaluation:** Test the models on larger, more diverse datasets to assess performance across different applicant populations and economic conditions.

- **Model Explainability:** Utilize explainable AI techniques, such as SHAP, to identify which applicant characteristics most influence lending decisions.

---

## 🙏 **Acknowledgements**

We would like to thank our Challenge Advisor, AI Studio Coach, and American Express and Break Through Tech representatives for their support and guidance on our project.
