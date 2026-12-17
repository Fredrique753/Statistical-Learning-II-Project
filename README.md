# Predicting Online Shoppers' Purchasing Intention Using Statistical Learning

## 1. Project Overview
This project applies supervised statistical learning techniques to predict whether an online shopping session results in a purchase.

The study compares three classification models:
- Logistic Regression
- Support Vector Machine (SVM)
- Deep Neural Network (DNN)

## 2. Project Objectives
1. Explore and preprocess the Online Shoppers Purchasing Intention dataset.
2. Develop and tune the three classification models.
3. Compare model performance using validation and independent test data.
4. Interpret model results and assess limitations.
5. Deploy an interactive application for predicting purchasing intention.

## 3. Dataset
**Source:** UCI Machine Learning Repository.

[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

The original dataset contains 12,330 observations and 18 variables. After removing 125 exact duplicate records, 12,205 sessions were retained for analysis.

## 4. Statistical Learning Methods
- Logistic Regression
- Polynomial-kernel Support Vector Machine
- Deep Neural Network

## 5. Model Performance
Independent test-set results:

| Model | Test AUC |
|---|---:|
| Deep Neural Network | 0.7600 |
| Logistic Regression | 0.7445 |
| Polynomial SVM | 0.7330 |

The DNN achieved the highest test AUC, while logistic regression provides an interpretable benchmark.

## 6. Repository Contents
| File | Description |
|---|---|
| `Online_Shoppers_Project_Report.pdf` | Final technical report |
| `Onlineshopper.Rmd` | R Markdown analysis |
| `Onlineshopper.html` | Rendered analysis output |
| `app.R` | Interactive Shiny application |
| `statistical_learning_models.rds` | Saved fitted models |
| `dnn_model.keras` | Saved neural network |
| `export_for_app.R` | Model export script |
| `requirements.txt` | Python dependencies |

## 7. Deployed Application
Access the interactive application here:

[Online Shoppers Purchasing Intention – Shiny Application](https://ogwangfred.shinyapps.io/online-shoppers-purchase-intention/)

The application accepts shopping-session characteristics and returns predicted purchase probabilities and classifications.

## 8. Reproducibility
The repository provides the analysis files, application code and saved model objects used in the project. Refer to the R Markdown file and application source code for the analysis and implementation details.

## 9. Authors
- OGWANG FRED
- ABATAKI WANI RICHARD

**Programme:** Master of Statistics  
**Institution:** Makerere University  
**Course:** Statistical Learning II – Examination Project

## 10. Acknowledgement
The study uses the Online Shoppers Purchasing Intention dataset from the UCI Machine Learning Repository. All data sources, software and tools used in the project are in the submitted report.
