# Assignment execution plan

1. Run `python train_models.py` in BITS Virtual Lab.
2. The script downloads UCI Steel Plates Faults (UCI ID 198).
3. It creates:
   - train_data.csv (~70%)
   - validation_data.csv (~15%)
   - test_data.csv (~15%)
4. All five required models are trained.
5. Validation data is used for model selection.
6. Each model is refit on train + validation.
7. Final metrics are calculated only on the held-out test set.
8. Five `.joblib` model files are saved.
9. Run `python generate_report.py`.
10. Run `streamlit run app.py`.
11. Add your GitHub and Streamlit links and BITS Lab screenshot to the final PDF.
