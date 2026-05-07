# PQC-IDS Defense: 7-Minute Demo Script

## 0:00 - 1:00 | Introduction (Slides 1 & 2)
"Hello everyone. Today I'm presenting PQC-IDS, a Post-Quantum TLS Intrusion Detection System. 
As the world transitions to quantum-resistant encryption like Kyber and Dilithium, traditional network defense heuristics are failing. Post-quantum TLS handshakes involve vastly different packet sizes and entropy distributions, rendering legacy signatures either blind or noisy. Our goal was to build a machine learning pipeline capable of securing these next-generation networks."

## 1:00 - 2:00 | Architecture & ML (Slides 3, 4, & 5)
"To solve this, we built an end-to-end ML platform. 
First, we extract 32 raw network features. To prevent data leakage, we wrapped all preprocessing—including missing value imputation and variance thresholding—into a strict scikit-learn Pipeline. 
For the model, we chose LightGBM over Logistic Regression and Random Forest due to its speed and native handling of categorical data. We tuned it with Optuna and, crucially, calibrated the outputs using Isotonic Regression. This ensures that when the system flags an anomaly with 95% confidence, it is statistically accurate."

## 2:00 - 3:00 | Performance & Explainability (Slides 6 & 7)
"Our test metrics exceeded all targets: an F1-score above 0.95 and an ROC-AUC of 0.98. 
But accuracy isn't enough; security analysts need to trust the system. So, we integrated SHAP (SHapley Additive exPlanations) directly into the inference engine. By using `tree_path_dependent` perturbation, our API returns the top 3 driving features for *every* prediction in less than 10 milliseconds."

## 3:00 - 5:30 | Live Demo (Dashboard & API)
*(Switch screen share to the Streamlit UI)*
"Let’s look at the system in action. This is our Streamlit dashboard, communicating with the FastAPI backend.
1. **Single Prediction Tab:** If I input the characteristics of a normal TLS 1.3 handshake and hit Predict, the model correctly classifies it as Normal. Notice the latency—around 5ms. 
2. **Anomaly Input:** If I flip this switch to simulate a downgraded TLS 1.2 connection with missing server records—a classic probe pattern—the system instantly catches it as an Anomaly. Here are the Top 3 SHAP features explaining *why* it made that decision.
3. **Batch Prediction:** Now let's upload a CSV of 1,000 traffic flows. The API processes these in chunks. Watch the progress bar. Done. We can download the results or look at the probability distribution graph."

## 5:30 - 6:30 | Observability & Drift (Slide 8 & Demo)
"Look at the bottom of the batch page. You'll see the **Drift Report**. 
We built a custom Drift Detector using Kolmogorov-Smirnov and Chi-Square tests, combined with Population Stability Index calculations. Because we didn't rely on bloated external libraries, we can validate the statistical integrity of massive traffic batches against our training data practically instantly. The green badge here means our model is still operating in a safe distribution."

## 6:30 - 7:00 | Conclusion (Slide 10)
"Under the hood, all requests are tracked with structured JSON logging and strict CI/CD pipelines. PQC-IDS is fast, explainable, and fully production-ready for the post-quantum era. 
Thank you. I'll now open the floor for questions."
