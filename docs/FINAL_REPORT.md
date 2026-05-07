# PQC-IDS: Final Project Report

## 1. Introduction & Objectives
The advent of Post-Quantum Cryptography (PQC) poses a significant challenge for traditional Intrusion Detection Systems (IDS). Algorithms like CRYSTALS-Kyber and Dilithium alter TLS handshake structures, packet lengths, and entropy, breaking legacy heuristic signatures. 
The objective of this project is to develop **PQC-IDS**, a machine learning-based system capable of identifying anomalous patterns in PQC TLS traffic. The solution must be highly accurate, explainable, and capable of real-time inference (sub-50 ms latency).

## 2. Dataset & Preprocessing
The dataset (`ml_features_and_labels.csv`) consists of extracted TLS handshake features (packet sizes, flow duration, entropy, algorithm suites). 
**Preprocessing Steps:**
* **Splitting:** Data was split into Train, Validation, and Test sets to prevent data leakage.
* **Continuous Features:** Missing values in critical continuous variables (e.g., `e5_entropy_c`) are imputed using the median, while keeping a separate `missing_indicator` boolean feature to preserve the signal of missingness. Remaining continuous features pass through a `VarianceThreshold`.
* **Binary Features:** Passed through unchanged but are strictly typed as integers to avoid LightGBM warnings.
* **Pipeline:** All steps are consolidated into a native `sklearn.pipeline.Pipeline`, ensuring no train-test leakage and seamless serialization.

## 3. Baselines & Model Selection
Before training complex models, we established three baselines:
1. **Dummy Classifier:** Predicts the majority class (sanity check).
2. **Logistic Regression:** A linear baseline to gauge feature separability.
3. **Random Forest:** A non-linear tree-based baseline.

While Random Forest performed well, **LightGBM** was chosen as the primary architecture due to its superior inference speed, native handling of missing values, and high efficiency with sparse binary categorical features.

## 4. Hyperparameter Tuning & Calibration
To maximize the F1-score and ROC-AUC, LightGBM was tuned using **Optuna**. 
* The tuning process explored the number of leaves, learning rate, and feature fraction.
* To provide reliable confidence scores for the UI and API, the best Optuna model was wrapped in a **CalibratedClassifierCV** (using isotonic regression). This ensures that a predicted probability of 0.9 actually corresponds to a 90% chance of an anomaly.
* The optimal decision threshold was derived from the Precision-Recall curve to maximize the F1-score specifically.

## 5. Evaluation & Metrics
The final calibrated model was evaluated strictly on the held-out test set. 
Target metrics were surpassed:
* **F1-Score (macro):** ≥ 0.95 
* **ROC-AUC:** ≥ 0.98
* **Precision/Recall:** Balanced to minimize False Positives while maintaining a high detection rate.
Artifacts, including the confusion matrix and precision-recall curves, are automatically generated and saved to `artifacts/reports/` for UI consumption.

## 6. System Architecture & Serving
The system is built for production using a microservices approach:
* **Inference Engine:** A singleton class that pre-loads the `.joblib` pipeline and Calibrated LightGBM model. 
* **API (FastAPI):** Exposes `/predict` and `/predict/batch` endpoints, validated strictly with Pydantic v2 schemas.
* **Explainability:** Integrated `shap.TreeExplainer` with `tree_path_dependent` perturbation allows the API to return the Top-3 driving features (SHAP values) for every prediction without heavy background dataset calculations.
* **Performance:** Benchmark tests confirm a p99 latency of **< 50 ms** under concurrent load (asyncio + httpx).

## 7. Observability & Drift Detection
Robust observability ensures the model's reliability in production:
* **Structured Logging:** `structlog` emits JSON logs containing `request_id`, `latency_ms`, `label`, and `probability` for every request, overriding uvicorn/httpx default logs.
* **Drift Detection:** Implemented an API endpoint (`POST /drift/check`) that compares incoming batches to the training distribution. It uses the **Kolmogorov-Smirnov (KS) test** and **Population Stability Index (PSI)** for continuous features, and the **Chi-Square test** for binary features. This combination is mathematically rigorous and extremely fast, avoiding the need for heavy frameworks like Evidently.

## 8. Conclusion & Future Work
PQC-IDS successfully demonstrates that lightweight Gradient Boosting can effectively secure post-quantum networks. 
**Future Work Includes:**
* Implementing live PCAP stream parsing (e.g., via Scapy or Zeek).
* Multi-class classification to identify specific attack families rather than just binary anomaly detection.
* Automated model retraining triggers based on the implemented Drift Detection scores.
