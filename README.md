# Fuzzy Logic-Based Clinical Decision Support System (CDSS)

A minimalist **Streamlit** web application that assesses patient risk from three vital signs—heart rate, systolic blood pressure, and oxygen saturation—using **Mamdani fuzzy inference** implemented entirely in Python and NumPy (no scikit-fuzzy or other fuzzy libraries).

## Features

- **Hand-rolled fuzzy logic:** Triangular and trapezoidal membership functions, rule-based inference, and centroid defuzzification written from scratch.
- **Text-based output:** Clear risk labels (`LOW RISK`, `MEDIUM RISK`, `HIGH RISK`) with a crisp 0–100% score.
- **Explainable rationale:** Dynamically lists which clinical rules fired and why.
- **Interactive UI:** Sidebar sliders for real-time assessment plus five preset verification scenarios.

## Requirements

```bash
pip install streamlit numpy
```

## Run the Application

```bash
streamlit run your_name_fuzzy_cdss.py
```

Then open the URL shown in your terminal (typically `http://localhost:8501`).

## Usage

1. Adjust **Heart Rate**, **Systolic BP**, and **SpO₂** sliders in the sidebar.
2. Review the **Risk Category**, **Risk Score**, and **Reasons / System Rationale** in the main panel.
3. Click any **Verification Panel** button to load a preset patient profile (healthy, high-risk, and intermediate cases).

## Disclaimer

This tool is for **educational and demonstration purposes only**. It is not a substitute for professional medical judgment, diagnosis, or treatment.

## Project Structure

| File | Description |
|------|-------------|
| `your_name_fuzzy_cdss.py` | Complete single-file application (math, inference, UI) |
| `README.md` | This documentation |
