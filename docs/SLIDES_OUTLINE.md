# PQC-IDS: 10-Slide Deck Outline

## Slide 1: Title Slide
* **Title:** PQC-IDS: Securing Post-Quantum Networks
* **Subtitle:** Machine Learning for Post-Quantum TLS Intrusion Detection
* **Visual:** Futuristic network lock / shield icon.
* **Speaker Notes:** "Welcome. Today I will present PQC-IDS, a robust, real-time intrusion detection system specifically engineered for the post-quantum cryptography era."

## Slide 2: The Problem
* **Header:** Traditional IDS is Going Blind
* **Content:** 
  * Transition to PQC (Kyber, Dilithium) fundamentally changes TLS handshakes.
  * Packets are larger, entropy distributions change.
  * Legacy heuristic signatures fail or generate massive false positives.
* **Visual:** Diagram showing a broken magnifying glass over a bloated TLS packet.

## Slide 3: The Solution (PQC-IDS)
* **Header:** A Machine Learning Approach
* **Content:**
  * Feature extraction based on flow duration, entropy, and PQC algorithm suites.
  * LightGBM ensemble classifier for high speed and accuracy.
  * End-to-end containerized microservices (API + UI).
* **Visual:** High-level Architecture Mermaid diagram (CSV -> Pipeline -> Model -> API -> UI).

## Slide 4: Data Engineering & Pipeline
* **Header:** Robust Feature Processing
* **Content:**
  * 32 raw features -> 29 transformed features.
  * Smart handling of missing values (Imputation + `missing_indicator`).
  * Packaged into a strict `sklearn.pipeline.Pipeline` to prevent data leakage.
* **Visual:** Code snippet or flow chart of the pipeline steps.

## Slide 5: Model Training & Calibration
* **Header:** Beyond the Baselines
* **Content:**
  * Outperformed Logistic Regression & Random Forest.
  * Tuned with Optuna for optimal hyperparameters.
  * Wrapped in `CalibratedClassifierCV` to provide mathematically sound confidence probabilities, not just raw scores.
* **Visual:** Calibration curve comparing raw LightGBM vs Calibrated.

## Slide 6: Stellar Performance Metrics
* **Header:** Beating the Benchmarks
* **Content:**
  * F1 Score: ≥ 0.95
  * ROC-AUC: ≥ 0.98
  * Latency: p99 < 50 ms (averages ~5 ms per request).
* **Visual:** ROC Curve and Confusion Matrix plots side-by-side.

## Slide 7: Explainable AI (SHAP)
* **Header:** Trust but Verify
* **Content:**
  * Security analysts need to know *why* a connection was flagged.
  * Integrated `shap.TreeExplainer`.
  * API returns the Top 3 features driving the anomaly score in real-time.
* **Visual:** Screenshot of the UI's SHAP bar chart for a single prediction.

## Slide 8: Observability & Drift Detection
* **Header:** Built for Production Day 2
* **Content:**
  * Structured JSON logging via `structlog`.
  * Statistical Data Drift Detection (KS-Test + PSI + Chi-Square).
  * Highly optimized math avoids the bloat of external monitoring tools.
* **Visual:** The UI Drift Report severity badge.

## Slide 9: Live Demo Walkthrough
* **Header:** Seeing is Believing
* **Content:**
  * Single Prediction form.
  * Batch Prediction CSV upload.
  * Metrics tracking tab.
* **Visual:** [Live Screen Share]

## Slide 10: Conclusion & Q&A
* **Header:** Future-Proofing Network Security
* **Content:**
  * PQC-IDS meets all MVP, Polish, and Stretch goals.
  * Fast, Explainable, production-ready.
  * **Future Work:** Streaming PCAP integration, Multi-class family classification.
* **Visual:** GitHub repo link or QR code.
