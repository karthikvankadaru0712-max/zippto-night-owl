# Zippto Night Owl: project folder

Extract the zip into ONE folder (for example C:\zippto or any folder). All commands below run from inside that folder.

## Files
- app.py, margin_logic.py        Streamlit dashboard (and the cost/margin logic)
- experiment_analysis.py         Free-delivery experiment analysis (writes the experiment/ folder)
- clean_data.py                  Rebuilds the cleaned orders from the raw data (writes orders_clean_rebuilt.parquet)
- orders_clean.parquet           Cleaned, delivered orders (316,981 rows) used by the dashboard
- stores.csv, cost_sheet.json, cost_rider_by_hour.csv, assignments.csv   Inputs to the dashboard
- experiment/                    Experiment result tables (read by the dashboard) and CHANGES.md
- data/                          Original dataset files (orders.csv, customers.csv, ...)

## Run locally (Windows PowerShell or any terminal)
pip install -r requirements.txt scipy statsmodels
python clean_data.py
python experiment_analysis.py --orders orders_clean.parquet --customers data/customers.csv --assignment data/experiment_assignment.csv --out experiment
streamlit run app.py

## Run in Google Colab
1. Upload zippto_project.zip (left panel, folder icon).
2. In a cell:
   !unzip -q zippto_project.zip
   %cd zippto_project
   !pip install -q statsmodels
   !python clean_data.py
   !python experiment_analysis.py --orders orders_clean.parquet --customers data/customers.csv --assignment data/experiment_assignment.csv --out experiment
3. Streamlit does not run inside Colab; the dashboard runs on Streamlit Cloud from the GitHub repo.

## Expected checks
- clean_data.py prints: 340249 336547 316981 10005, then rows 316981, since launch 173726, night SL 29343
- experiment_analysis.py ends with: written to experiment
- Dashboard: Hour band = Night only, since launch -> margin per order -21.52
