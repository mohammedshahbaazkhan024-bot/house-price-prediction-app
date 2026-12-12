
# House Price Prediction App

## Project Overview

This project uses Machine Learning to predict
approximate median house values using housing data.

It is built using Python, Pandas, Scikit-learn
and Streamlit.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Linear Regression
- Streamlit
- Joblib

## Features

- Housing dataset analysis
- Data preprocessing
- Linear Regression model
- Model evaluation
- Interactive user interface
- Real-time price prediction

## Dataset

California Housing Dataset from Scikit-learn.

It contains 20,640 observations and 8 input features.

The target represents median house value for an area.

## Project Structure

```text
01-House-Price-Prediction/
│
├── data/
├── models/
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project folder:

```bash
cd 01-House-Price-Prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train_model.py
```

## Run the Application

```bash
streamlit run app.py
```

## Machine Learning Algorithm

Linear Regression

## Evaluation Metrics

- MAE
- MSE
- RMSE
- R2 Score

## Limitations

The model predicts approximate median house values
for geographic areas. It is not an individual
property valuation tool.

## Author

Your Name

## Future Improvements

- Compare multiple regression algorithms
- Improve prediction accuracy
- Add interactive visualizations
- Add more housing datasets
- Improve the user interface
