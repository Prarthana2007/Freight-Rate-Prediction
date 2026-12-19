from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
DECEMBER_PREDICTIONS_PATH = ROOT / "december_predictions.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"
METRICS_PATH = ROOT / "validation_metrics.json"
CHART_PATH = ROOT / "scorer_results" / "candidate_december.png"
REPORT_PATH = ROOT / "Freight_Rate_Prediction_Report.pdf"
TARGET = "posted_rate"
CATEGORICAL_FEATURES = ["pickup", "delivery", "equipment"]
OPTIONAL_NUMERIC_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
]
NUMERIC_FEATURES = [
    "distance",
    "weight",
    "days_since_start",
    "day_of_week",
    "month",
    "day_of_month",
    "day_of_year",
    "day_of_year_sin",
    "day_of_year_cos",
]
COMMON_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
VALIDATION_FEATURES = CATEGORICAL_FEATURES + OPTIONAL_NUMERIC_FEATURES + NUMERIC_FEATURES
REQUIRED_FEATURES = ["pickup", "delivery", "distance", "equipment", "weight", "date"]


def read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    return pd.read_csv(path)


def prepare_features(
    frame: pd.DataFrame, date_origin: pd.Timestamp, include_optional: bool = False
) -> pd.DataFrame:
    missing = set(REQUIRED_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Input is missing required feature columns: {sorted(missing)}")

    result = pd.DataFrame(index=frame.index)
    for column in CATEGORICAL_FEATURES:
        result[column] = frame[column].fillna("Unknown").astype(str)

    numeric_columns = ["distance", "weight"]
    if include_optional:
        missing_optional = set(OPTIONAL_NUMERIC_FEATURES) - set(frame.columns)
        if missing_optional:
            raise ValueError(f"Input is missing validation features: {sorted(missing_optional)}")
        numeric_columns.extend(OPTIONAL_NUMERIC_FEATURES)
    for column in numeric_columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if np.isinf(values.dropna()).any():
            raise ValueError(f"Feature {column} contains infinite values")
        result[column] = values

    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Input contains {int(dates.isna().sum())} invalid or missing dates")
    day_of_year = dates.dt.dayofyear
    result["days_since_start"] = (dates - date_origin).dt.days.astype(float)
    result["day_of_week"] = dates.dt.dayofweek.astype(float)
    result["month"] = dates.dt.month.astype(float)
    result["day_of_month"] = dates.dt.day.astype(float)
    result["day_of_year"] = day_of_year.astype(float)
    result["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    result["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return result[VALIDATION_FEATURES if include_optional else COMMON_FEATURES]


def validate_target(frame: pd.DataFrame) -> pd.Series:
    if TARGET not in frame.columns:
        raise ValueError(f"Labeled development data must contain target column {TARGET!r}")
    target = pd.to_numeric(frame[TARGET], errors="coerce")
    invalid = target.isna() | ~np.isfinite(target) | (target <= 0)
    if invalid.any():
        raise ValueError(f"Target contains {int(invalid.sum())} invalid or non-positive values")
    return target.astype(float)


def chronological_split(
    frame: pd.DataFrame, features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Timestamp]:
    dates = pd.to_datetime(frame["date"], errors="coerce")
    unique_dates = pd.Index(dates.dropna().unique()).sort_values()
    if len(unique_dates) < 5:
        raise ValueError("At least five distinct dates are required for chronological validation")
    split_index = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * 0.8)))
    split_date = pd.Timestamp(unique_dates[split_index])
    train_mask = dates < split_date
    holdout_mask = ~train_mask
    if not train_mask.any() or not holdout_mask.any():
        raise ValueError("Chronological split produced an empty training or holdout set")
    return (
        features.loc[train_mask],
        features.loc[holdout_mask],
        target.loc[train_mask],
        target.loc[holdout_mask],
        split_date,
    )


def new_model(iterations: int = 1500) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations,
        depth=8,
        learning_rate=0.04,
        loss_function="RMSE",
        random_seed=42,
        l2_leaf_reg=5,
        thread_count=-1,
        allow_writing_files=False,
        verbose=False,
    )


def fit_holdout_model(
    train_x: pd.DataFrame,
    holdout_x: pd.DataFrame,
    train_y: pd.Series,
    holdout_y: pd.Series,
) -> tuple[CatBoostRegressor, np.ndarray, int]:
    model = new_model()
    model.fit(
        train_x,
        train_y,
        cat_features=CATEGORICAL_FEATURES,
        eval_set=(holdout_x, holdout_y),
        early_stopping_rounds=100,
        verbose=False,
    )
    return model, model.predict(holdout_x), max(1, int(model.get_best_iteration()) + 1)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "r2": float(1 - np.sum(np.square(errors)) / np.sum(np.square(actual - actual.mean()))),
    }


def summarize_data(frame: pd.DataFrame) -> dict[str, object]:
    dates = pd.to_datetime(frame["date"], errors="coerce")
    numeric = frame.select_dtypes(include=["number"])
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "date_start": str(dates.min().date()),
        "date_end": str(dates.max().date()),
        "missing_values": {
            column: int(count)
            for column, count in frame.isna().sum().items()
            if count > 0
        },
        "duplicate_rows": int(frame.duplicated().sum()),
        "unique_pickup_locations": int(frame["pickup"].nunique(dropna=True)),
        "unique_delivery_locations": int(frame["delivery"].nunique(dropna=True)),
        "equipment_values": sorted(frame["equipment"].dropna().astype(str).unique().tolist()),
        "target_min": float(numeric[TARGET].min()),
        "target_median": float(numeric[TARGET].median()),
        "target_max": float(numeric[TARGET].max()),
    }


def write_report(
    metrics_data: dict[str, object],
    data_summary: dict[str, object],
    train_rows: int,
    holdout_rows: int,
    split_date: pd.Timestamp,
    validation_iterations: int,
    december_iterations: int,
) -> None:
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Freight Rate Prediction", styles["Title"]),
        Paragraph("Model validation and submission summary", styles["Heading2"]),
        Spacer(1, 0.12 * inch),
        Paragraph("Data and quality review", styles["Heading1"]),
        Paragraph(
            f"The labeled development set contains {data_summary['rows']:,} rows and "
            f"{data_summary['columns']} columns, spanning {data_summary['date_start']} to "
            f"{data_summary['date_end']}. It has {data_summary['duplicate_rows']:,} exact "
            f"duplicate rows. Pickup and delivery cover "
            f"{data_summary['unique_pickup_locations']} and "
            f"{data_summary['unique_delivery_locations']} distinct locations, respectively. "
            f"Equipment values: {', '.join(data_summary['equipment_values'])}.",
            styles["BodyText"],
        ),
        Spacer(1, 0.08 * inch),
        Paragraph(
            f"Missing development values: {json.dumps(data_summary['missing_values'], sort_keys=True)}. "
            "Missing numeric values are left missing for CatBoost's native numeric handling; "
            "missing categorical values are labeled Unknown. Invalid dates and invalid target "
            "rates are rejected. The load identifier is excluded from model features.",
            styles["BodyText"],
        ),
        Paragraph("Feature and model approach", styles["Heading1"]),
        Paragraph(
            "CatBoost regression predicts posted_rate. For validation loads, the model uses "
            "pickup/delivery/equipment, distance, weight, calendar features, coordinates, "
            "market_index, and quote_signal when supplied. A separate December model uses only "
            "the fields present in the December inputs; this avoids inventing unavailable "
            "coordinates or market signals.",
            styles["BodyText"],
        ),
        Paragraph("Validation design and results", styles["Heading1"]),
        Paragraph(
            f"Validation is chronological: the earliest 80% of distinct development dates "
            f"form the training subset and all later dates form the holdout. The cutoff is "
            f"{split_date.date()}; {train_rows:,} rows train the holdout model and "
            f"{holdout_rows:,} later rows evaluate future-date generalization. Early stopping "
            f"selects training duration separately for each feature set. Final models are refit "
            f"on all labeled rows using {validation_iterations} iterations for validation "
            f"predictions and {december_iterations} iterations for December predictions.",
            styles["BodyText"],
        ),
        Spacer(1, 0.08 * inch),
    ]

    model_metrics = metrics_data["validation_feature_holdout_metrics"]
    common_metrics = metrics_data["december_feature_holdout_metrics"]
    baseline_metrics = metrics_data["baseline_rate_per_mile_metrics"]
    table = Table(
        [
            ["Holdout model", "MAE ($)", "RMSE ($)", "R-squared"],
            [
                "CatBoost: validation features",
                f"{model_metrics['mae']:.2f}",
                f"{model_metrics['rmse']:.2f}",
                f"{model_metrics['r2']:.4f}",
            ],
            [
                "CatBoost: December features",
                f"{common_metrics['mae']:.2f}",
                f"{common_metrics['rmse']:.2f}",
                f"{common_metrics['r2']:.4f}",
            ],
            [
                "Rate-per-mile baseline",
                f"{baseline_metrics['mae']:.2f}",
                f"{baseline_metrics['rmse']:.2f}",
                f"{baseline_metrics['r2']:.4f}",
            ],
        ],
        hAlign="LEFT",
        colWidths=[2.7 * inch, 1.25 * inch, 1.35 * inch, 1.1 * inch],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9DAFB3")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            table,
            Spacer(1, 0.12 * inch),
            Paragraph("December 2025 prediction chart", styles["Heading1"]),
            Paragraph(
                "The chart uses the required fixed lane and equipment/weight inputs, with only "
                "the date changing. The scorer validated the 12,000 validation predictions and "
                "all 31 daily December predictions before generating this figure.",
                styles["BodyText"],
            ),
            Spacer(1, 0.1 * inch),
            Image(str(CHART_PATH), width=6.4 * inch, height=2.85 * inch),
        ]
    )
    document = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="Freight Rate Prediction Report",
    )
    document.build(story)


def main() -> None:
    train = read_csv(TRAIN_PATH, "Labeled development data")
    validation = read_csv(VALIDATION_PATH, "Validation data")
    template = read_csv(TEMPLATE_PATH, "Validation prediction template")
    december = read_csv(DECEMBER_PATH, "December chart inputs")

    target = validate_target(train)
    training_dates = pd.to_datetime(train["date"], errors="coerce")
    if training_dates.isna().any():
        raise ValueError("Labeled development data contains invalid or missing dates")
    date_origin = training_dates.min()
    common_features = prepare_features(train, date_origin)
    validation_features = prepare_features(train, date_origin, include_optional=True)
    common_train_x, common_holdout_x, train_y, holdout_y, split_date = chronological_split(
        train, common_features, target
    )
    validation_train_x = validation_features.loc[common_train_x.index]
    validation_holdout_x = validation_features.loc[common_holdout_x.index]
    _, common_holdout_predictions, december_iterations = fit_holdout_model(
        common_train_x, common_holdout_x, train_y, holdout_y
    )
    _, validation_holdout_predictions, validation_iterations = fit_holdout_model(
        validation_train_x, validation_holdout_x, train_y, holdout_y
    )
    baseline_rate_per_mile = float(
        np.median(
            train_y.to_numpy()
            / common_train_x["distance"].replace(0, np.nan).to_numpy()
        )
    )
    baseline_predictions = common_holdout_x["distance"].to_numpy() * baseline_rate_per_mile

    data_summary = summarize_data(train)
    report_metrics: dict[str, object] = {
        "model": "CatBoostRegressor",
        "target": TARGET,
        "split_strategy": "chronological 80% of distinct dates for training, latest 20% for holdout; shared cutoff for both feature sets",
        "split_date": str(split_date.date()),
        "train_rows": int(len(common_train_x)),
        "holdout_rows": int(len(common_holdout_x)),
        "holdout_date_start": str(
            pd.to_datetime(train.loc[common_holdout_x.index, "date"]).min().date()
        ),
        "holdout_date_end": str(
            pd.to_datetime(train.loc[common_holdout_x.index, "date"]).max().date()
        ),
        "validation_model_iterations": validation_iterations,
        "december_model_iterations": december_iterations,
        "validation_feature_holdout_metrics": metrics(
            holdout_y.to_numpy(), validation_holdout_predictions
        ),
        "december_feature_holdout_metrics": metrics(
            holdout_y.to_numpy(), common_holdout_predictions
        ),
        "baseline_rate_per_mile_metrics": metrics(
            holdout_y.to_numpy(), baseline_predictions
        ),
        "development_summary": data_summary,
        "validation_features": VALIDATION_FEATURES,
        "december_features": COMMON_FEATURES,
    }

    final_validation_model = new_model(validation_iterations)
    final_validation_model.fit(
        validation_features, target, cat_features=CATEGORICAL_FEATURES, verbose=False
    )
    final_december_model = new_model(december_iterations)
    final_december_model.fit(
        common_features, target, cat_features=CATEGORICAL_FEATURES, verbose=False
    )

    validation_model_features = prepare_features(
        validation, date_origin, include_optional=True
    )
    raw_predictions = final_validation_model.predict(validation_model_features)
    if len(raw_predictions) != len(validation) or not np.isfinite(raw_predictions).all():
        raise ValueError("Model produced missing or non-finite validation predictions")
    raw_predictions = np.maximum(raw_predictions, 0.01)

    expected_ids = set(validation["load_id"].astype(str))
    template_ids = set(template["load_id"].astype(str))
    if len(validation) != 12_000 or expected_ids != template_ids:
        raise ValueError("Validation IDs and prediction template IDs do not match the required 12,000 rows")
    if validation["load_id"].duplicated().any() or template["load_id"].duplicated().any():
        raise ValueError("Validation data and prediction template must have unique load_id values")
    prediction_by_id = dict(zip(validation["load_id"].astype(str), raw_predictions))
    prediction_output = template[["load_id"]].copy()
    prediction_output["predicted_rate"] = prediction_output["load_id"].astype(str).map(
        prediction_by_id
    )
    if prediction_output["predicted_rate"].isna().any():
        raise ValueError("Could not align predictions to every template load_id")
    prediction_output.to_csv(PREDICTIONS_PATH, index=False, float_format="%.2f")

    december_model_features = prepare_features(december, date_origin)
    december_predictions = final_december_model.predict(december_model_features)
    if not np.isfinite(december_predictions).all():
        raise ValueError("Model produced missing or non-finite December predictions")
    december["predicted_rate"] = np.maximum(december_predictions, 0.01)
    december.to_csv(DECEMBER_PREDICTIONS_PATH, index=False, float_format="%.2f")

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "score.py"),
            "--predictions",
            str(PREDICTIONS_PATH),
            "--december-predictions",
            str(DECEMBER_PREDICTIONS_PATH),
        ],
        cwd=ROOT,
        check=True,
    )
    METRICS_PATH.write_text(json.dumps(report_metrics, indent=2), encoding="utf-8")
    write_report(
        report_metrics,
        data_summary,
        len(common_train_x),
        len(common_holdout_x),
        split_date,
        validation_iterations,
        december_iterations,
    )

    print(
        "Validation-feature holdout MAE: "
        f"${report_metrics['validation_feature_holdout_metrics']['mae']:.2f}"
    )
    print(
        "Validation-feature holdout RMSE: "
        f"${report_metrics['validation_feature_holdout_metrics']['rmse']:.2f}"
    )
    print(
        "December-feature holdout MAE: "
        f"${report_metrics['december_feature_holdout_metrics']['mae']:.2f}"
    )
    print(f"Rate-per-mile baseline MAE: ${report_metrics['baseline_rate_per_mile_metrics']['mae']:.2f}")
    print(f"Validation predictions: {PREDICTIONS_PATH}")
    print(f"December predictions: {DECEMBER_PREDICTIONS_PATH}")
    print(f"Validation metrics: {METRICS_PATH}")
    print(f"Chart: {CHART_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
