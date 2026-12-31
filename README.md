# Diabetes Prediction Using Machine Learning
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sakshyam-diabetes-prediction.streamlit.app)

## Project Overview
This project implements a hyperparameter-tuned Random Forest classifier to predict diabetes classification using eight medical and demographic features. The project covers the complete machine learning lifecycle, including data preprocessing, model comparison, hyperparameter optimization, decision threshold selection, model evaluation, and application deployment.

My motivation for choosing this project stems from a family history of diabetes on my mother's side and my interest in exploring applications of artificial intelligence in healthcare.

## Project Objectives
- Compare multiple machine learning algorithms and identify a model that maximizes specificity while targeting a minimum recall of 80%.
- Prevent data leakage during preprocessing
- Optimize model hyperparameters
- Reduce false negatives through threshold optimization
- Develop an interactive user interface
- Containerize the application for reproducibility

## Dataset
Data Source: https://www.kaggle.com/datasets/mragpavank/diabetes <br>
The dataset contains 8 input features and 1 target variable with a total of 768 observations.
| Feature | Description|
| :---: | :---: |
| Pregnancies | number of pregnancies |
| Glucose | Plasma glucose concentration |
| Blood Pressure | Diastolic blood pressure (mmHg) |
| Skin Thickness | Triceps skinfold thickness (mm) |
| Insulin | Two-hour serum insulin (µU/mL) |
| Age | Age in years |
| BMI | Body mass index (kg/m²) |
| Diabetes Pedigree Function | Family-history-based diabetes predisposition score |
| Outcome(Target Variable) | Binary target label (0 = negative, 1 = positive) |

### Class Distribution
- Negative: 500 observations(65.10%)
- Positive: 268 observations(34.90%)

## Machine Learning Methodology
### 1. Data Cleaning and Preprocessing
The dataset was examined to identify missing values, invalid measurements, and class distribution. Zero values in Glucose, Blood Pressure, Skin Thickness, Insulin, and BMI were treated as missing values and converted to NaN, as zero is not a valid measurement for these features.

Median imputation was used to handle missing values, and StandardScaler was applied where appropriate. Scikit-learn pipelines were implemented to prevent data leakage during preprocessing and cross-validation.

### 2. Dataset Splitting
The dataset was divided into an 80:20 development-test split using stratified sampling to preserve the original class distribution.

Development set: 614 observations<br>
Test set: 154 observations

The development set was used for model comparison, hyperparameter optimization, and threshold selection.

### 3. Model Comparison
Five machine learning classification algorithms were trained and evaluated:

Logistic Regression<br>
Decision Tree<br>
Random Forest<br>
K-Nearest Neighbors (KNN) <br>
Support Vector Machine (SVM)

Stratified five-fold cross-validation was performed to evaluate model performance across different subsets of the development data. Models were compared using accuracy, precision, recall, F1-score, and ROC-AUC.

### 4. Hyperparameter Optimization
GridSearchCV was used to optimize the hyperparameters of Logistic Regression, Random Forest, and Support Vector Machine. ROC-AUC was selected as the scoring metric to evaluate each model's ability to distinguish between positive and negative classes independently of a specific classification threshold.

### 5. Decision Threshold Optimization
Instead of relying on the default classification threshold of 0.50, out-of-fold probability predictions were generated using cross-validation.

Different classification thresholds were evaluated with the objective of maximizing specificity while maintaining a minimum recall of 80%. This approach was chosen to reduce false negatives while limiting unnecessary false positives.

Random Forest was selected with a decision threshold of 0.33, achieving a development recall of 81.31% and specificity of 72.50%.

### 6. Final Model Evaluation
The selected Random Forest model was trained on the complete development set and evaluated on the test set using the optimized threshold of 0.33.

The final model achieved a ROC-AUC of 0.8228, an accuracy of 72.73%, and a recall of 79.63%. Although the test recall fell slightly below the targeted 80%, the number of false negatives decreased from 27 in the initial Logistic Regression baseline to 11 in the final Random Forest model, at the expense of an increase in false positives.

The test set had previously been examined during baseline experimentation, which limits the independence of the final evaluation.

### 7. Model Serialization and Deployment
The trained model pipeline, optimized decision threshold, feature names, and preprocessing information were serialized using Joblib.

A separate prediction module was developed to handle input validation, preprocessing, and model inference. An interactive web application was built using Streamlit to allow users to enter feature values and view the model's predicted probability and classification.

The application was containerized using Docker with pinned dependencies, a lightweight Python base image, and a non-root application user to improve reproducibility, portability, and security.

## Model Performance
### Model: Random Forest
| Metric|Value |
| :---: | :---: | 
|ROC-AUC |0.8228|
|Decision Threshold |0.33|
|Accuracy |72.73%|
|Precision |58.11%|
|Recall| 79.63%|
|Specificity| 69.00%|
|F1-Score| 67.19%|

### Results<br>
|Metric|Baseline LR|Final RF|
| :---: | :---: | :---: |
|Accuracy|70.78%|72.73%|
|Recall|50.00%|79.63%|
|Specificity|82.00%|69.00%|
|ROC-AUC|0.8130|0.8228|
|False Positive| 18|31|
|False Negative|27| 11|

Compared to the initial Logistic Regression baseline, the final Random Forest model increased recall from 50.00% to 79.63% and reduced false negatives by 59.26%. However, this improvement came at the expense of specificity, which decreased from 82.00% to 69.00%. This reflects the trade-off between detecting more positive cases and increasing false positives. The improvement resulted from both model selection and decision threshold optimization, rather than the classification algorithm alone.

## Application Screenshots
### Application Interface

![Application Interface](assets/application.png)

### Example Prediction

![Example Prediction](assets/prediction.png)

### ROC Curve

![Final ROC Curve](assets/roc_curve.png)

## Technology Stack
|Technology | Purpose|
|:---:|:---:|
|Python|  Programming language|
|Pandas|	Data manipulation|
|NumPy|	Numerical computation|
|Scikit-learn	|Machine learning|
|Matplotlib|	Visualization|
|Joblib	|Model serialization|
|Streamlit|	Web application|
|Docker	|Containerization|
|Git|	Version control|
|Google Colab	|Model development|

## Repository Structure
```
diabetes_prediction/<br>
├── .streamlit/<br>
│   └── config.toml<br>
├── assets/<br>
│   ├── application.png<br>
│   ├── prediction.png<br>
│   └── roc_curve.png<br>
├── notebooks/<br>
│   └── DiabetesPrediction.ipynb<br>
├── tests/<br>
│   └── test_predict.py<br>
├── .dockerignore<br>
├── .gitignore<br>
├── app.py<br>
├── diabetes_model.joblib<br>
├── Dockerfile<br>
├── predict.py<br>
├── README.md<br>
└── requirements.txt
```

## Installation and Usage
### Clone the Repository
```bash
git clone https://github.com/sakshyam-tandukar/diabetes-prediction.git
cd diabetes-prediction
```

### Method 1 — Local Python environment
``` bash
conda create -n diabetes_ml python=3.13
conda activate diabetes_ml
pip install -r requirements.txt
streamlit run app.py 
```

### Method 2 — Docker
``` bash
docker build -t diabetes-prediction:1.1 .
docker run -p 127.0.0.1:8501:8501 diabetes-prediction:1.1 
```

## Limitations
- The dataset only contains 768 records which is relatively small 
- The dataset doesn't represent all demographics
- Missing measurements requiring median imputation.
- Lack of external clinical validation.
- Hyperparameter and threshold selection using the same development dataset.
- Holdout data was previously examined during baseline experimentation.
- Model probabilities have not been calibrated.
- Final holdout recall fell slightly below the targeted 80%.

## Future Work
- Evaluate the model using larger and more diverse datasets.
- Implement nested cross-validation.
- Investigate probability calibration.
- Explore model explainability using SHAP.
- Evaluate performance across demographic subgroups where suitable data is available.

** THIS APPLICATION ISN'T INTENDED FOR MEDICAL USE. STRICTLY FOR LEARNING PURPOSES ONLY!!! **
