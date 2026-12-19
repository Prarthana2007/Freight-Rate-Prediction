# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## Setup

Use Python 3.10 or newer. From the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_model.py
```

The pipeline uses a chronological holdout from the labeled development data, trains CatBoost models, and writes:

- `validation_predictions.csv`
- `december_predictions.csv` (generated separately; assessment input preserved)
- `validation_metrics.json`
- `scorer_results/candidate_december.png`
- `Freight_Rate_Prediction_Report.pdf`

The validation model uses every available feature, including coordinates and market signals. The December chart model uses only features present in its input because those coordinates and market signals are not provided there. Both feature sets are evaluated on the same chronological holdout. `load_id` is used only to align validation predictions to the submission template.

To run only the scorer after generating predictions:

```powershell
.\.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link

The Loom recording must be created and uploaded by the candidate; the project cannot create a camera-on recording or publish an accessible GitHub repository without the candidate's account and approval.
