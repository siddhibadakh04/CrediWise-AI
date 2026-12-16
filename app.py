from flask import Flask, render_template, request, jsonify, send_file
import io
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Models")

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

MAX_RECORDS = 150000

lr_model = joblib.load(
    os.path.join(MODEL_DIR, "logistic_regression_model.pkl")
)

xgb_model = joblib.load(
    os.path.join(MODEL_DIR, "xgboost_model.pkl")
)

feature_names = joblib.load(
    os.path.join(MODEL_DIR, "feature_names.pkl")
)

input_medians = joblib.load(
    os.path.join(MODEL_DIR, "input_medians.pkl")
)

raw_features = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents"
]

def prepare_input(data):

    cleaned_data = {}

    for feature in raw_features:

        value = data.get(feature)

        if value is None or str(value).strip() == "":
            value = input_medians[feature]

        try:
            value = float(value)
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid value entered for {feature}."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{feature} must contain a valid finite number."
            )

        if value < 0:
            raise ValueError(
                f"{feature} cannot be negative."
            )

        cleaned_data[feature] = value

    if cleaned_data["age"] <= 0:
        raise ValueError("Age must be greater than zero.")

    df_input = pd.DataFrame([cleaned_data])

    df_input["income_to_debt_ratio"] = (
        df_input["MonthlyIncome"] /
        (df_input["DebtRatio"] + 0.01)
    )

    df_input["utilization_per_line"] = (
        df_input["RevolvingUtilizationOfUnsecuredLines"] /
        (df_input["NumberOfOpenCreditLinesAndLoans"] + 0.01)
    )

    df_input["total_late_payments"] = (
        df_input["NumberOfTime30-59DaysPastDueNotWorse"]
        + df_input["NumberOfTime60-89DaysPastDueNotWorse"]
        + df_input["NumberOfTimes90DaysLate"]
    )

    df_input["age_squared"] = df_input["age"] ** 2

    df_input["income_per_age"] = (
        df_input["MonthlyIncome"] /
        (df_input["age"] + 0.01)
    )

    df_input = df_input[feature_names]

    df_input = df_input.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if df_input.isnull().values.any():
        raise ValueError(
            "Unable to prepare valid input features."
        )

    return df_input

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/assessment")
def assessment():
    return render_template("assessment.html")

@app.route("/dashboard")
def dashboard():

    xgb_classifier = xgb_model.named_steps["classifier"]

    importances = xgb_classifier.feature_importances_

    importance_data = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True
    )[:10]

    feature_labels = [
        item[0] for item in importance_data
    ]

    feature_values = [
        round(float(item[1]), 4)
        for item in importance_data
    ]

    return render_template(
        "dashboard.html",
        feature_labels=feature_labels,
        feature_values=feature_values
    )

@app.route("/bulk-assessment")
def bulk_assessment():
    return render_template("bulk_assessment.html")

@app.route("/model-comparison")
def model_comparison():
    return render_template("model_comparison.html")

@app.route("/analytics")
def analytics():

    xgb_classifier = xgb_model.named_steps["classifier"]

    importances = xgb_classifier.feature_importances_

    importance_data = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True
    )[:10]

    feature_labels = [item[0] for item in importance_data]

    feature_values = [
        round(float(item[1]), 4)
        for item in importance_data
    ]

    return render_template(
        "analytics.html",
        feature_labels=feature_labels,
        feature_values=feature_values
    )

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "success": False,
                "error": "No borrower data received."
            }), 400

        input_df = prepare_input(data)

        lr_probability = float(
            lr_model.predict_proba(input_df)[0][1]
        )

        xgb_probability = float(
            xgb_model.predict_proba(input_df)[0][1]
        )

        primary_probability = xgb_probability

        if primary_probability < 0.30:
            risk_level = "Low Risk"

        elif primary_probability < 0.60:
            risk_level = "Medium Risk"

        else:
            risk_level = "High Risk"

        return jsonify({
            "success": True,
            "lr_probability": round(lr_probability * 100, 2),
            "xgb_probability": round(xgb_probability * 100, 2),
            "primary_probability": round(
                primary_probability * 100, 2
            ),
            "risk_level": risk_level
        })

    except ValueError as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

    except Exception as e:

        app.logger.exception("Individual prediction error")

        return jsonify({
            "success": False,
            "error": "An error occurred while generating the prediction."
        }), 500

@app.route("/download-report", methods=["POST"])
def download_report():

    try:
        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "success": False,
                "error": "No borrower information received."
            }), 400

        # Prepare borrower input
        input_df = prepare_input(data)

        # Generate predictions
        lr_probability = float(
            lr_model.predict_proba(input_df)[0][1]
        )

        xgb_probability = float(
            xgb_model.predict_proba(input_df)[0][1]
        )

        # Determine risk level
        if xgb_probability < 0.30:
            risk_level = "Low Risk"
        elif xgb_probability < 0.60:
            risk_level = "Medium Risk"
        else:
            risk_level = "High Risk"

        # Create PDF in memory
        buffer = io.BytesIO()

        pdf = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=45,
            leftMargin=45,
            topMargin=45,
            bottomMargin=45
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            textColor=colors.HexColor("#10213A"),
            alignment=TA_CENTER,
            fontSize=22,
            spaceAfter=15
        )

        heading_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#1769D2"),
            spaceBefore=15,
            spaceAfter=10
        )

        story = []

        # Report title
        story.append(
            Paragraph("CrediWise AI", title_style)
        )

        story.append(
            Paragraph(
                "Credit Risk Assessment Report",
                styles["Heading2"]
            )
        )

        story.append(Spacer(1, 10))

        story.append(
            Paragraph(
                "Generated on: "
                + datetime.now().strftime("%d %B %Y, %I:%M %p"),
                styles["Normal"]
            )
        )

        story.append(Spacer(1, 20))

        # Borrower information
        story.append(
            Paragraph("Borrower Financial Information", heading_style)
        )

        borrower_data = [
            ["Financial Indicator", "Value"]
        ]

        for feature in raw_features:
            borrower_data.append([
                feature,
                str(data.get(feature, input_medians[feature]))
            ])

        borrower_table = Table(
            borrower_data,
            colWidths=[300, 180]
        )

        borrower_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
            colors.HexColor("#10213A")),

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),

            ("PADDING", (0, 0), (-1, -1), 7),

            ("BACKGROUND", (0, 1), (-1, -1),
            colors.HexColor("#F3F8FF"))
        ]))

        story.append(borrower_table)

        # Prediction results
        story.append(
            Paragraph("Model Prediction Results", heading_style)
        )

        prediction_data = [
            ["Model", "Estimated Default Probability"],
            ["Logistic Regression",
             f"{lr_probability * 100:.2f}%"],
            ["XGBoost",
             f"{xgb_probability * 100:.2f}%"]
        ]

        prediction_table = Table(
            prediction_data,
            colWidths=[250, 230]
        )

        prediction_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
            colors.HexColor("#10213A")),

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),

            ("PADDING", (0, 0), (-1, -1), 8),

            ("BACKGROUND", (0, 1), (-1, -1),
            colors.HexColor("#F3F8FF"))
        ]))

        story.append(prediction_table)

        # Risk classification
        story.append(
            Paragraph("Final Risk Assessment", heading_style)
        )

        story.append(
            Paragraph(
                f"<b>Primary Model:</b> XGBoost<br/><br/>"
                f"<b>Estimated Default Probability:</b> "
                f"{xgb_probability * 100:.2f}%<br/><br/>"
                f"<b>Risk Classification:</b> {risk_level}",
                styles["Normal"]
            )
        )

        # Disclaimer
        story.append(Spacer(1, 25))

        story.append(
            Paragraph("Important Disclaimer", heading_style)
        )

        story.append(
            Paragraph(
                "CrediWise AI is an academic machine learning "
                "prototype. The probabilities in this report are "
                "experimental model estimates based on historical "
                "data. They are not actual loan approval decisions, "
                "financial advice, or guarantees of future "
                "borrower behavior.",
                styles["Normal"]
            )
        )

        # Generate PDF
        pdf.build(story)

        buffer.seek(0)

        return send_file(
            buffer,
            as_attachment=True,
            download_name="CrediWise_Credit_Assessment_Report.pdf",
            mimetype="application/pdf"
        )

    except ValueError as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

    except Exception:

        app.logger.exception("PDF report generation error")

        return jsonify({
            "success": False,
            "error": "Unable to generate the PDF report."
        }), 500

@app.route("/bulk-predict", methods=["POST"])
def bulk_predict():

    try:

        if "file" not in request.files:
            return jsonify({
                "success": False,
                "error": "Please upload a CSV file."
            }), 400

        file = request.files["file"]

        if file.filename == "":
            return jsonify({
                "success": False,
                "error": "No file selected."
            }), 400

        if not file.filename.lower().endswith(".csv"):
            return jsonify({
                "success": False,
                "error": "Please upload a CSV file only."
            }), 400

        try:
            df = pd.read_csv(file)
        except Exception:
            return jsonify({
                "success": False,
                "error": "Unable to read the CSV file. Please check its format."
            }), 400

        if df.empty:
            return jsonify({
                "success": False,
                "error": "The uploaded CSV file is empty."
            }), 400

        if len(df) > MAX_RECORDS:
            return jsonify({
                "success": False,
                "error": (
                    f"Maximum {MAX_RECORDS:,} borrower records "
                    "allowed per upload."
                )
            }), 400

        missing_columns = [
            column for column in raw_features
            if column not in df.columns
        ]

        if missing_columns:
            return jsonify({
                "success": False,
                "error": (
                    "Missing required CSV columns: "
                    + ", ".join(missing_columns)
                )
            }), 400

        prepared_rows = []

        for index, row in df.iterrows():

            try:

                prepared_row = prepare_input(row.to_dict())

                prepared_rows.append(prepared_row.iloc[0].to_dict())

            except ValueError as e:

                return jsonify({
                    "success": False,
                    "error": (
                        f"Invalid data in CSV row {index + 2}: {str(e)}"
                    )
                }), 400

        input_df = pd.DataFrame(
            prepared_rows,
            columns=feature_names
        )

        lr_probabilities = lr_model.predict_proba(
            input_df
        )[:, 1]

        xgb_probabilities = xgb_model.predict_proba(
            input_df
        )[:, 1]

        results = []

        for i in range(len(input_df)):

            lr_probability = float(lr_probabilities[i])

            xgb_probability = float(xgb_probabilities[i])

            if xgb_probability < 0.30:
                risk_level = "Low Risk"

            elif xgb_probability < 0.60:
                risk_level = "Medium Risk"

            else:
                risk_level = "High Risk"

            result_row = df.iloc[i].to_dict()

            result_row["lr_probability"] = round(
                lr_probability, 4
            )

            result_row["xgb_probability"] = round(
                xgb_probability, 4
            )

            result_row["risk_level"] = risk_level

            results.append(result_row)

        return jsonify({
            "success": True,
            "total_records": len(results),
            "results": results
        })

    except Exception as e:

        app.logger.exception("Bulk prediction error")

        return jsonify({
            "success": False,
            "error": "An error occurred while processing the CSV file."
        }), 500

@app.route("/test-css")
def test_css():
    return "Flask is working!"

if __name__ == "__main__":
    app.run(debug=True)