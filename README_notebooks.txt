Run order (open the folder FYP MACHINE LEARNING in VS Code, select the .venv kernel):
  00_EDA.ipynb                 data checks and EDA (all datasets)
  01_AI4I_models.ipynb         split, tune, validate, test (about 6 min)
  02_SyntheticA_models.ipynb   same steps (about 8 min)
  03_SyntheticB_models.ipynb   same steps (about 8 min)
  04_Comparison.ipynb          compares the three results (seconds)
Keep pipeline.py in the same folder as the notebooks. All notebooks need data/ with the three CSV files.
04_Comparison also writes results/all_test_results.csv, which app.py reads.
