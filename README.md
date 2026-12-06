# Predicting Concrete Strength Without Breaking It: A Physics-Informed Neural Network

*Course project: AI in Civil Engineering · BITS Pilani · Aug – Dec 2024*

## The question
The standard way to measure concrete's compressive strength is to crush a sample, which destroys it. Non-destructive tests such as **ultrasonic pulse velocity (UPV)** and **electrical resistivity** are quick and cheap, but their readings have to be converted into strength. **Can a model predict compressive strength accurately from these non-destructive readings?**

## Data
- **4,419 laboratory measurements**: cement type, additives, aggregate type, design strength, curing age (days), UPV (m/s), electrical resistivity (Ω·cm) → **compressive strength (MPa)**
- 70% / 15% / 15% train / validation / test split; numerical inputs standardised

## Approach
1. **Exploratory analysis:** distributions, pair plots, box plots and a correlation heatmap (`notebooks/01_eda.ipynb`)
2. **Empirical baseline:** fitted the coefficients of an engineering equation with SciPy `curve_fit` (`notebooks/02_empirical_equation.ipynb`):
   Cs = A·log(age+1) + C·exp(D·UPV/1000) + F·log(ER)
3. **Neural network (PyTorch):** a feed-forward network with batch normalisation, AdamW, a learning-rate scheduler and early stopping
4. **Physics-informed loss:** total loss = prediction error + λ₁ × (gap from the empirical equation) + λ₂ × (penalty for physically impossible values). This keeps predictions consistent with engineering knowledge, not just the data (`notebooks/03_pinn_model.ipynb`; earlier experiments in `notebooks/04_training_experiments.ipynb`)

## Result
**Test R² ≈ 0.97** on held-out samples. A comparison of actual and predicted strength for 100 random samples is in `data/sample_predictions_100.csv`; the trained model is saved in `models/`.

## Web demo
I wrapped the trained model in a small **Flask web app** (`app/`): enter curing age, UPV, resistivity and aggregate type, and it returns the predicted compressive strength.

    cd app
    pip install flask torch numpy
    python app.py   # then open http://127.0.0.1:5000

## Why it matters
A quick, non-destructive site test combined with this model could give engineers a reliable strength estimate without sending samples to a lab.

## Limitations & next steps
- All samples come from one dataset, so the model should be tested on concrete from other sources before field use.
- The physics-loss weights were tuned by hand. Next step: a systematic search, plus SHAP analysis to show which inputs drive predictions.
- The notebooks were written in Google Colab, so file paths point to `/content/`. Change them to `data/concrete_ndt.csv` to run them locally.

## Files
- `data/concrete_ndt.csv`: dataset (4,419 samples)
- `notebooks/01_eda.ipynb`: exploratory analysis
- `notebooks/02_empirical_equation.ipynb`: empirical baseline
- `notebooks/03_pinn_model.ipynb`: final physics-informed model
- `notebooks/04_training_experiments.ipynb`: earlier training version
- `models/concrete_strength_model.pth`: trained weights
- `app/`: Flask web demo
- `report/Application_of_AI_in_Civil_Engineering.pdf`: project report

**Tools:** Python · PyTorch · scikit-learn · SciPy · pandas · Seaborn · Flask
