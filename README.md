# V5 Demand Forecasting Bot

Streamlit app for store-product demand forecasting using a trained LightGBM (V5) model. The app performs inference only; it does not retrain the model.

## Project Structure

```text
.
├── app.py                         # Streamlit inference app
├── requirements.txt               # Python dependencies
├── data/                          # Model and parquet data files
├── notebook/                      # Data inspection, EDA, feature engineering, modeling notebooks
├── archive/                       # Archived experiments/data
└── venv/                          # Local virtual environment (ignored by git)
```

## Requirements

- Python 3.10+ recommended
- Dependencies in `requirements.txt`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

## Expected Data Files

`app.py` expects these files in `data/`:

- `demand_model_v5_final.txt` - trained LightGBM model
- `train.parquet` - training/history data
- `train_features_v5_final.parquet` - pair/store-product mapping source

The app also reports final V5 evaluation metrics in the UI and uses a saved global calibration factor during inference.

## Notes

- Large data/model artifacts and local environments are excluded via `.gitignore`.
- `notebook/demand_forecasting_v5_final.ipynb` contains the V5 modeling workflow.
