# airbnb-price-prediction
Machine learning project exploring Airbnb listing price prediction across 10 international cities using Python and Scikit-learn.
Airbnb Listing Price Prediction Using Machine Learning

Project Overview

This project explores the application of machine learning techniques to predict Airbnb listing prices across 10 international cities. Using a dataset containing approximately 280,000 listings, the project investigates how geographical, property-related and accommodation characteristics contribute to listing prices.

The project follows a practical machine learning workflow, covering data cleaning, exploratory data analysis (EDA), feature engineering, preprocessing, model development, hyperparameter tuning and performance evaluation.

A Random Forest Regressor was selected as the final model after comparing multiple regression approaches.

The project was developed using Python and Google Colab, with Scikit-learn serving as the primary machine learning framework.

---

Problem Statement

Airbnb listing prices vary considerably across locations and property types. Factors such as geographical location, number of bedrooms, accommodation capacity and property characteristics can influence how hosts price their listings.

The objective of this project was to investigate these relationships and develop a machine learning model capable of estimating listing prices using available listing characteristics.

Rather than treating each city as an isolated prediction problem, a pooled modelling approach was adopted to explore price prediction across multiple international markets within a unified framework.

Project Objectives

The main objectives were to:

1. Prepare and clean a large Airbnb listings dataset for machine learning.
2. Conduct exploratory data analysis to understand the distribution of listing prices and relevant variables.
3. Identify and engineer useful predictive features.
4. Develop a preprocessing pipeline suitable for numerical and categorical variables.
5. Train and compare different regression models.
6. Optimise the selected model through hyperparameter tuning.
7. Evaluate model performance using appropriate regression metrics.
8. Investigate feature importance and understand the variables contributing most to model predictions.

---

Dataset Description

The project used an Airbnb listings dataset containing:

Dataset characteristic| Description
Total listings| 279,712
Number of cities| 10
Original variables| 33
Target variable| "price_usd"
Training records| 223,679
Testing records| 55,920
Processed features| 435

The original dataset contained information relating to:

- Listing and property characteristics.
- Host information.
- Geographical location.
- Accommodation capacity.
- Bedroom availability.
- Amenities.
- Booking conditions.
- Review-related information.

The target variable was "price_usd", representing listing prices in US dollars.

An 80:20 training and testing split was used to separate model development from final performance evaluation.

Data availability: The original dataset is not included in this repository. This avoids unnecessarily duplicating large source files. Refer to the dataset source and access instructions associated with the project when making the data available.

---

Methodology and Workflow

The project was completed through the following stages.

1. Data Cleaning and Preparation

The initial dataset was inspected to understand its structure, data types, missing values and inconsistencies.

The preparation process involved:

- Handling missing and inconsistent values.
- Removing invalid price observations.
- Checking accommodation capacity and other numerical variables for invalid values.
- Identifying unrealistic or invalid numerical ranges.
- Handling categorical and numerical variables appropriately.
- Preparing the target variable for modelling.

2. Exploratory Data Analysis

Exploratory analysis was performed to investigate the characteristics of Airbnb listings and their relationship with listing prices.

The analysis examined:

- Price distribution and variability.
- Differences between cities.
- Property and room types.
- Accommodation capacity.
- Bedroom distribution.
- Geographical patterns.
- Relationships between numerical variables.

The analysis also revealed a highly right-skewed price distribution, making appropriate target transformation and evaluation particularly important.

3. Feature Engineering

Feature engineering was performed to improve the representation of listing characteristics.

This included:

- Deriving host experience from host registration information.
- Extracting useful information from the amenities variable.
- Preparing geographical and property-related features.
- Encoding categorical variables.
- Removing identifiers and unsuitable variables.

Features unavailable at the time a new listing is created were excluded from the intended prediction scenario to reduce temporal data leakage.

4. Data Preprocessing

A preprocessing workflow was developed to prepare the data for machine learning.

The process included:

- Numerical feature preparation.
- Categorical feature encoding.
- Missing-value handling.
- Transformation of the target variable.

The final processed dataset contained 435 features.

5. Model Development

Three regression approaches were evaluated:

Model| Purpose
Dummy Regressor| Establish a baseline prediction performance
Ridge Regression| Evaluate a regularised linear regression approach
Random Forest Regressor| Capture nonlinear relationships and feature interactions

The models were compared using consistent evaluation procedures.

6. Hyperparameter Tuning

Hyperparameter tuning was conducted to improve the performance of the Random Forest model.

The selected configuration used the following parameters:

Parameter| Value
Number of estimators| 100
Maximum depth| 16
Maximum features| 0.5
Minimum samples per leaf| 5
Minimum samples split| 2
Bootstrap| True
Criterion| Squared Error
Random state| 42

A logarithmic transformation ("log1p") was applied to the target variable during modelling, with predictions converted back to the original price scale using the inverse transformation ("expm1").

---

Model Evaluation and Results

The final model selected was the Random Forest Regressor.

Its performance was evaluated using the held-out test dataset.

Final Model Performance

Evaluation metric| Result
Mean Absolute Error (MAE)| $46.99
Root Mean Squared Error (RMSE)| $315.91
R-squared (R²)| 0.123
Median Absolute Error| $14.85

Comparison with Baseline

The Random Forest model was also compared against the Dummy Regressor baseline.

Metric| Dummy Baseline| Random Forest
MAE| $76.22| $46.99
RMSE| $340.27| $315.91
R²| -0.017| 0.123

The Random Forest achieved:

- Approximately 38.3% improvement in MAE.
- Approximately 7.2% improvement in RMSE.
- An increase in R² from -0.017 to 0.123.

These results indicate that the Random Forest model performed better than the baseline approach, although its overall predictive performance remained limited.

Interpreting the Results

The difference between the MAE and RMSE suggests that prediction errors were not evenly distributed. While many predictions were relatively close to their actual values, some substantial errors increased the RMSE considerably.

The R² score of 0.123 indicates that the model explained approximately 12.3% of the variance in the target variable on the test dataset.

These results highlight the difficulty of predicting Airbnb listing prices across different international markets using the available listing characteristics alone.

The model should therefore be regarded as an exploratory predictive model rather than a highly accurate pricing solution.

---

Feature Importance Analysis

Feature importance was examined to understand which variables contributed most to the Random Forest model's predictions.

The five most influential features were:

Feature| Importance
Istanbul city indicator| 0.3549
Latitude| 0.1222
Longitude| 0.1152
Bedrooms| 0.1101
Accommodates| 0.0527

These five features collectively accounted for approximately 75.5% of the model's reported feature importance.

The results highlight the importance of geographical information in the model's predictions, alongside property characteristics such as bedroom count and accommodation capacity.

Important: Feature importance indicates predictive contribution within the fitted model. It does not establish that a feature directly causes a change in listing prices.

---

Limitations

Although the project demonstrated a complete machine learning workflow, some limitations affected the final model's performance.

1. Limited predictive performance: The R² score of 0.123 indicates that the model captured only a relatively small proportion of the variation in listing prices.

2. Large prediction errors: The RMSE was considerably higher than the MAE, suggesting the presence of some substantial prediction errors.

3. Geographical variation: Airbnb pricing patterns differ across cities, and a pooled model may not capture every city's individual market characteristics equally well.

4. Unobserved pricing factors: Listing prices may also be influenced by demand, seasonality, local events, competition and other factors not adequately represented in the available features.

5. Feature importance limitations: The reported importance scores describe the fitted model's internal feature contributions and should not be interpreted as causal relationships.

These limitations provide opportunities for further investigation and model improvement.

---

Key Learning Outcomes

Working on this project provided practical experience in:

- Handling large, real-world datasets using Pandas.
- Conducting exploratory data analysis.
- Identifying data quality issues.
- Performing feature engineering.
- Building preprocessing pipelines.
- Applying regression algorithms.
- Tuning machine learning hyperparameters.
- Evaluating regression models using multiple metrics.
- Interpreting feature importance.
- Understanding the challenges of predictive modelling across different geographical markets.

The project also reinforced the importance of evaluating models critically rather than relying solely on the selection of an algorithm or a single performance metric.

---

Technologies and Tools

Technology| Application
Python| Primary programming language
Google Colab| Development environment
Pandas| Data manipulation and analysis
NumPy| Numerical operations
Matplotlib| Data visualisation
Scikit-learn| Preprocessing, model development and evaluation

---

Reproducing the Project

The project was developed in Google Colab.

To explore or reproduce the work:

1. Clone or download this repository.
2. Open the notebooks using Google Colab or a compatible Jupyter environment.
3. Obtain the original dataset and place it in the appropriate data directory.
4. Install the required Python libraries.
5. Update dataset paths where necessary.
6. Execute the notebooks in their intended order, beginning with data preparation and ending with model evaluation.

The original dataset is not bundled with the repository, so the notebooks require access to the relevant data files before execution.

---

Future Improvements

Potential directions for further development include:

- Exploring gradient boosting algorithms such as XGBoost, LightGBM and HistGradientBoosting.
- Investigating city-specific models and alternative pooled modelling strategies.
- Exploring additional geographical and property-related features.
- Conducting more detailed residual analysis.
- Investigating methods for improving predictions on high-priced listings.
- Evaluating alternative target transformations and loss functions.
- Exploring explainability techniques such as SHAP.

---

Conclusion

This project explored the application of machine learning to Airbnb listing price prediction across 10 international cities using approximately 280,000 listings.

Through data preparation, exploratory analysis, feature engineering and regression modelling, a Random Forest Regressor was developed and evaluated against a baseline model.

Although the final model achieved better performance than the baseline, its predictive accuracy remained modest. This provided an opportunity to examine the limitations of the available features, understand the challenges of modelling heterogeneous markets and identify possible directions for improvement.

Beyond the final performance metrics, the project provided valuable practical experience in developing and evaluating a machine learning workflow using a large real-world dataset.

---

Author: Abdulkareem Abdullahi

Project Area: Machine Learning | Regression | Data Science

Primary Tools: Python, Pandas, NumPy, Matplotlib, Scikit-learn and Google Colab
