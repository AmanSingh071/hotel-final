# StayWise — Hotel Cancellation Intelligence (Q5)

## Run locally
1. Extract the archive.
2. Open a terminal in the folder containing `app.py`.
3. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```
5. Open the local URL shown by Streamlit (normally http://localhost:8501).

## Included
- `app.py`: Streamlit dashboard, booking form, cancellation probability, and business recommendations.
- `best_cancellation_model.joblib`: selected fitted pipeline.
- `model_metrics.json`: selected model, Q4-style metrics, and feature list.
- `input_schema.json`: input controls and valid category options.
- `hotel_bookings.csv`: source hotel-booking dataset.
- `dashboard_sample.csv`: representative data used for dashboard charts.

## Model selection and reported metrics
The included app artifact was trained on the original cleaned hotel-booking data using an 80/20 stratified split (random_state=42), excluding `reservation_status`, `reservation_status_date`, identifier fields, and Faker-generated guest attributes. Random Forest and AdaBoost were compared on the same untouched real test set; the model with the higher ROC-AUC was selected.

Selected model: **Random Forest**
- Accuracy: 0.7587
- Precision: 0.5390
- Recall: 0.8435
- F1: 0.6577
- ROC-AUC: 0.8762

These are the metrics for the bundled model artifact. If your final Colab Q4 run produced different metrics or a different winning model, replace the files in `models/` with the exact final Q4 fitted model and its metrics before submission.

## Important notes
- The dashboard uses a representative sample of the source dataset to keep the app responsive.
- The prediction is decision support, not a guarantee or a reason to automatically reject a guest.
- Faker-generated guest profiles are synthetic and are excluded from prediction features.


All application files are stored directly in the repository root; no nested asset folders are required.
