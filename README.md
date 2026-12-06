# AI in Civil Engineering: Predicting Concrete Strength using an ANN

**Course project** · Department of Civil Engineering, BITS Pilani · Aug – Dec 2024

A neural network that predicts the **compressive strength of concrete** from non-destructive test data, mainly ultrasonic pulse velocity (UPV), so that strength can be estimated without crushing a sample.

📄 **Report:** [Application of AI in Civil Engineering (PDF)](report/Application_of_AI_in_Civil_Engineering.pdf)

---

## Project summary

| | |
|---|---|
| **Question** | Can compressive strength be predicted reliably from UPV, electrical resistivity and curing age? |
| **Data** | 4,419 lab measurements: aggregate type, design strength, curing age, UPV, resistivity and measured strength |
| **Approach** | Exploratory analysis → fitted empirical equation as a baseline → PyTorch neural network whose loss also respects the empirical equation |
| **Result** | Test R² ≈ 0.97 on held-out data |
| **Tools** | Python, PyTorch, scikit-learn, SciPy, pandas, Seaborn, Flask |

## Approach
1. **Exploratory analysis:** distributions, pair plots and correlations between the test readings and strength
2. **Empirical baseline:** fitted the coefficients of a strength equation, `Cs = A·log(age+1) + C·exp(D·UPV/1000) + F·log(ER)`, with SciPy
3. **Neural network:** a feed-forward network with batch normalisation, dropout, early stopping and learning-rate scheduling (70 / 15 / 15 train / validation / test split)
4. **Loss function:** prediction error, plus a term that keeps predictions close to the empirical equation, plus a penalty for physically impossible values

## Repository structure

```
├── notebooks/
│   ├── 01_eda.ipynb                  # exploratory analysis
│   ├── 02_empirical_equation.ipynb   # empirical baseline
│   └── 03_neural_network_model.ipynb # model training and evaluation
├── data/
│   ├── concrete_ndt.csv              # dataset
│   └── sample_predictions_100.csv    # actual vs predicted, 100 samples
├── models/concrete_strength_model.pth
├── app/                              # small Flask demo page
├── report/                           # project report (PDF)
└── requirements.txt
```

## Demo
`app/` contains a simple web page that loads a trained model and returns a predicted strength for the values you enter.

```bash
pip install -r requirements.txt
cd app && python app.py      # then open http://127.0.0.1:5000
```

## Notes
- The notebooks were first written in Google Colab and keep their saved outputs. File paths now point to `data/`.
- All samples come from one dataset, so results may not hold for concrete from other sources.
