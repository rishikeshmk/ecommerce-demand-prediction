# E-Commerce Demand Prediction

A machine learning project that analyzes historical e-commerce sales data and predicts future product demand. The project includes data preprocessing, exploratory data analysis, visualization, and forecasting using Linear Regression and Random Forest models.

## Features

- Data preprocessing and feature engineering
- Monthly sales trend analysis
- Top-selling products analysis
- Regional sales and profit analysis
- Seasonal demand analysis
- Demand forecasting using machine learning
- Model performance comparison

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset

The dataset contains e-commerce transaction data with the following attributes:

- Order Date
- Product Name
- Category
- Region
- Sales
- Profit

Additional features such as Month, Year, and lagged sales values were created during preprocessing.

## Exploratory Data Analysis

The project performs:

- Monthly sales trend visualization
- Top 10 products by sales analysis
- Regional sales and profit comparison
- Seasonal sales pattern analysis

## Machine Learning Models

### Linear Regression

- MAE: 2361.70
- R² Score: 0.188

### Random Forest Regressor

- MAE: 2201.17
- R² Score: 0.286

## Results

| Model | MAE | R² Score |
|--------|--------|--------|
| Linear Regression | 2361.70 | 0.188 |
| Random Forest Regressor | 2201.17 | 0.286 |

The Random Forest model achieved better forecasting performance with lower prediction error and a higher R² score.

## Installation

```bash
git clone https://github.com/rishikeshmk/ecommerce-demand-prediction.git
cd ecommerce-demand-prediction
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

```bash
python demand_prediction.py
```

## Project Structure

```text
ecommerce-demand-prediction/
├── demand_prediction.py
├── ecommerce_data.csv
└── README.md
```

## Author

Rishikesh MK