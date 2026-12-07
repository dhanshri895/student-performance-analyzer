# Student Performance Analyzer

**Name:** **Dhanshri Sainath Kawtikwar**
**Roll Number:** **51030**
**Course:** **MCA First Year** 
**College:** **College Name**

A mini project that analyzes student data, predicts the final grade of a student using machine learning, and shows the results on an interactive dashboard. It combines **Python**, **DMBI** (data preprocessing, business intelligence dashboard, clustering) and **AIML** (regression models).

## Dataset

- Source: UCI Machine Learning Repository, *Student Performance* dataset (`student-mat.csv`)
- 395 students and 33 columns (study time, failures, absences, family background, free time, health and more)
- No missing values and no duplicate rows
- Target column: **G3**, the final grade (0 to 20)

## Data Preprocessing

- Removed the 38 students with G3 = 0. They scored normally in the earlier periods, so they most likely did not take the final exam. This left 357 students for the models.
- Encoded 13 two-value columns (such as sex, school, internet) as 0 and 1 using `map()`.
- One-hot encoded 4 multi-value columns (Mjob, Fjob, reason, guardian) using `get_dummies`, which increased the columns from 33 to 42.
- Removed G1 and G2 from the inputs to avoid data leakage. They are the earlier grades and almost give away G3. This left 39 input columns.
- Split the data 80/20 into 285 training and 72 test students (`random_state=42`).

## Machine Learning Models

Three regression models were trained to predict G3 and compared on the test set.

| Model | R² | MAE |
|---|---|---|
| Linear Regression | 0.20 | 2.32 |
| Decision Tree (max depth 5) | -0.05 | 2.46 |
| Random Forest (100 trees, max depth 5) | 0.21 | 2.22 |

- **R²** shows how much of the variation in grades the model explains. **MAE** is the average prediction error in marks out of 20.
- The Random Forest performed best, with an average error of about 2.2 marks. The single Decision Tree overfitted and did worse than simply guessing the average.
- Scores are modest because G1 and G2 were excluded, so the models only use student background and habits.

## Key Findings

- The strongest factors in the Random Forest were **failures** and **absences**, followed by school support, health and study time.
- Students with more study time had higher average final grades, and students with more past failures had lower grades. These are correlations, not proof of cause.
- K-Means clustering (using habits only, not grades) found three groups:
  - **At-risk** (46 students): high absences and most failures, average G3 of 9.2
  - **Social** (126 students): go out and drink the most, average G3 of 11.1
  - **Focused** (185 students): study the most and have the fewest absences, average G3 of 12.4

## Dashboard Features

Built with Streamlit (`app.py`):

- 4 KPIs: total students, average final grade, pass percentage (G3 of 10 or more), average absences
- Charts: distribution of final grades, distribution of absences, average grade by study time, average grade by past failures
- Sidebar filters for sex and school
- "Predict final grade" tool that uses the trained Random Forest
- Cluster summary table and chart

## How to Run

1. Install Anaconda (Python 3) and Streamlit: `pip install streamlit`
2. Download `student-mat.csv` from the UCI repository and put it in the `data` folder.
3. Open `notebooks/01_data_exploration.ipynb` and run all cells. This creates the saved model files in `data`.
4. Open a terminal in the project folder and run:

```
streamlit run app.py
```

## Project Structure

```
student-performance-analyzer/
├── app.py                      (Streamlit dashboard)
├── data/                       (dataset and saved files)
├── notebooks/
│   └── 01_data_exploration.ipynb
└── README.md
```

## Libraries Used

pandas, numpy, matplotlib, seaborn, scikit-learn, streamlit, joblib

## Limitations and Future Work

- R² is only about 0.2 because G1 and G2 were removed on purpose, and the dataset is small.
- The pass percentage on the dashboard includes the 38 students with G3 = 0.
- The cluster section does not respond to the sidebar filters.
- Future work: try more models, tune parameters, and use more data.

![Dashboard overview](images/dashboard.png.png)

![Absences chart](images/absences.png.png)

![Study time chart](images/studytime.png.png)

![Failures chart](images/failures.png.png)

![Prediction and clusters](images/prediction_clusters.png.png)

![grades chart](images/grades.png.png)
