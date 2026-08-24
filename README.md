# Predictive Maintenance & Machine Health Intelligence System

A basic Python dashboard for machine condition monitoring and failure prediction.

## Features

- CSV upload or built-in synthetic demo data
- Data cleaning and validation
- IQR-based sensor anomaly detection
- Random Forest failure prediction
- Accuracy, precision, recall and F1-score
- Confusion matrix
- Feature importance
- 0–100 machine health score
- Interactive sensor-value prediction
- Simple professional Streamlit dashboard

## Project files

```text
predictive_maintenance_basic/
├── app.py
├── requirements.txt
└── README.md
```

## Run locally

1. Create a virtual environment (recommended):

```bash
python -m venv .venv
```

2. Activate it.

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Start the dashboard:

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## CSV format

Your CSV should contain these columns:

```text
Temperature
Pressure
Vibration
RotationSpeed
Torque
OperatingHours
Failure
```

`Failure` should be `0` for normal operation and `1` for failure.

The loader also accepts a few common alternatives such as `RPM`, `Hours`, and `Failed`.

## How it works

### 1. Cleaning
Numeric sensor columns are converted to numbers. Rows with missing required values and duplicate rows are removed.

### 2. Anomaly detection
Each sensor is checked with the simple IQR rule:

- below Q1 − 1.5 × IQR → abnormal
- above Q3 + 1.5 × IQR → abnormal

This is intended as a straightforward demonstration, not a certified industrial alarm system.

### 3. Failure model
A `RandomForestClassifier` is trained using the six sensor/usage features. The data is split into training and test sets with stratification.

### 4. Health score
The dashboard calculates a simple 0–100 score from configured demo operating ranges. This is separate from the ML model.

### 5. Interactive prediction
The entered sensor values are passed to the trained model to produce:

- predicted state
- failure probability
- machine health score

## Important

The included demo dataset is synthetic. Its purpose is to make the project run immediately without a database or external data source.

For real predictive maintenance, replace the demo data and health ranges with validated machine data, engineering limits, maintenance history, and a production-appropriate validation strategy.
