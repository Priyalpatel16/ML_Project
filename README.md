# Sensor-Based Human Activity Classification

## Overview

This project builds a supervised machine-learning pipeline to classify activities from multivariate wearable-sensor time series. Each sample is represented by a five-second window containing 250 time steps across 23 sensor channels (5,750 raw features).

The notebook covers data validation, sensor-signal cleaning, feature engineering, model comparison, hyperparameter optimization, evaluation, and generation of a competition submission file.

## Dataset

The notebook expects the following Kaggle competition files:

```text
/kaggle/input/competitions/iml-class-project/
├── train.csv
├── test.csv
└── sample_submission.csv
```

- `train.csv`: sample ID, sensor measurements, and target label.
- `test.csv`: sample ID and sensor measurements.
- `sample_submission.csv`: required submission structure.

Each sensor window contains:

- **250 time steps**
- **23 sensor channels**
- **5,750 raw measurements per sample**

The target column is used for supervised training. The test file does not contain target labels.

## Methodology

### 1. Data validation and preprocessing

- Verify the expected number and ordering of sensor columns.
- Convert decimal-comma values to decimal-point notation.
- Convert sensor measurements to numeric values.
- Treat common missing-value tokens and the sentinel value `9999` as missing.
- Remove exact duplicate sensor windows after checking that duplicate windows have consistent labels.
- Preserve the alignment between features and target labels.

### 2. Feature engineering

Raw sensor windows are reshaped to `(samples, 250, 23)` and converted into statistical features.

For each sensor channel, the pipeline calculates:

- Mean and standard deviation
- Median, minimum, and maximum
- 25th and 75th percentiles
- Root mean square (RMS)
- Mean absolute value
- Mean and standard deviation of first differences

Additional features include:

- Euclidean magnitudes for selected three-axis accelerometer, gyroscope, and magnetometer groups.
- Segment-level mean and standard deviation after dividing each five-second window into five one-second segments.

Infinite values are converted to missing values before model fitting.

### 3. Model development

The notebook evaluates the following classifiers:

- Dummy Classifier (baseline)
- K-Nearest Neighbors (KNN)
- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting

Preprocessing and estimators are combined using scikit-learn pipelines. Median imputation is applied to missing engineered features; feature scaling is included for distance-based and linear/kernel models.

### 4. Model selection and hyperparameter optimization

- Compare baseline algorithms using **5-fold stratified cross-validation**.
- Tune selected models using `RandomizedSearchCV` and stratified cross-validation.
- Compare tuned candidates on a separate validation split.
- Evaluate the selected candidate on an internal hold-out test split.
- The notebook includes both SVM and Extra Trees experiments; the later workflow performs additional Extra Trees tuning and uses the resulting estimator for final training and prediction.

The data split is stratified into 60% training, 20% validation, and 20% internal testing.

### 5. Evaluation

The notebook uses:

- Accuracy
- Macro F1-score
- Per-class precision, recall, and F1-score
- Confusion matrix
- Extra Trees feature importance

Macro F1 is included to assess performance across classes without allowing larger classes to dominate the metric.

### 6. Final Model Performance

The selected Extra Trees model was trained on the complete labelled training dataset and used for final prediction.

- **Submission accuracy: 97%**

## Tech Stack

- Python
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook / Kaggle
