# COVID-19 dashboard

Explore historical COVID-19 cases, vaccination and testing data with Streamlit, pandas and Plotly. Filter records, inspect trends and export a filtered summary as CSV.

## Run locally

Use Python 3.11 as a starting point for the pinned dependencies. From the repository root, run

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit.

## Data and troubleshooting

[app.py](app.py) reads local CSV files by relative path. If a file is missing, check the working directory and preserve the original filenames, including spaces.

- **Cases** — `updated_final_cleaned_covid_data.csv`, `cleaned_covid_19_data_2020_2024.csv` and `covid_19 data 2020 to 2023.csv`
- **Vaccination and testing** — `covid_vaccine_statewise.csv` and `StatewiseTestingDetails.csv`
- **Regression demo** — `covid_ml_ready.csv`

The charts reflect the loaded files. The linear regression example extrapolates historical trends for learning purposes.

Voice input uses Google's speech recognition service and requires network access. Use the on-screen controls if you prefer to keep audio off external services.
