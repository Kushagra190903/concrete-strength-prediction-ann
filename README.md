# AI in Civil Engineering: Predicting Concrete Strength using an Artificial Neural Network

Course project · Department of Civil Engineering, BITS Pilani · Aug – Dec 2024

## Overview
Measuring concrete's compressive strength usually means crushing a sample. This project uses non-destructive test data, mainly **ultrasonic pulse velocity (UPV)** together with electrical resistivity and curing age, to predict compressive strength with a neural network.

## Report
- [Project report (PDF)](report/Application_of_AI_in_Civil_Engineering.pdf)

## Data
- 4,419 laboratory measurements: cement type, additives, aggregate type, design strength, curing age (days), UPV (m/s), electrical resistivity (Ω·cm) and compressive strength (MPa)
- 70% / 15% / 15% split into training, validation and test sets

## Method
1. **Exploratory analysis:** distributions, pair plots and correlations (`notebooks/01_eda.ipynb`)
2. **Empirical equation:** fitted the coefficients of a strength equation with SciPy (`notebooks/02_empirical_equation.ipynb`)
3. **Neural network (PyTorch):** a feed-forward network with feature scaling, batch normalisation, early stopping and learning-rate scheduling
4. **Loss function:** prediction error plus a term that keeps predictions close to the empirical equation, and a penalty for physically impossible values (`notebooks/03_pinn_model.ipynb`; an earlier version is in `notebooks/04_training_experiments.ipynb`)

## Result
Test R² of about 0.97. Predictions for 100 random samples are in `data/sample_predictions_100.csv`.

## Demo
`app/` contains a small Flask web page that loads the trained model and returns a predicted strength from the inputs.

    cd app
    pip install flask torch numpy
    python app.py

## Notes
- The notebooks were written in Google Colab, so file paths point to `/content/`. Change them to `data/concrete_ndt.csv` to run locally.
- All data comes from one dataset, so results may not generalise to other sources.

**Tools:** Python, PyTorch, scikit-learn, SciPy, pandas, Seaborn, Flask
