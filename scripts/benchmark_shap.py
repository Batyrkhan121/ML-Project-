import time
import numpy as np
import shap
from pathlib import Path
import joblib
from pqc_ids.config import MODELS_DIR, MODEL_VERSION

def run_benchmark():
    artifact_path = MODELS_DIR / f"pqc_ids_{MODEL_VERSION}.joblib"
    artifact = joblib.load(artifact_path)
    model = artifact["calibrated_model"].base_estimator
    
    # Dummy data
    x_transformed = np.random.randn(1, 29)
    
    # 1. Without optimization
    explainer_slow = shap.TreeExplainer(model)
    
    # Warmup
    _ = explainer_slow.shap_values(x_transformed)
    
    t0 = time.perf_counter()
    for _ in range(100):
        _ = explainer_slow.shap_values(x_transformed)
    t1 = time.perf_counter()
    slow_latency = (t1 - t0) / 100 * 1000
    
    # 2. With optimization
    explainer_fast = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    
    # Warmup
    _ = explainer_fast.shap_values(x_transformed)
    
    t0 = time.perf_counter()
    for _ in range(100):
        _ = explainer_fast.shap_values(x_transformed)
    t1 = time.perf_counter()
    fast_latency = (t1 - t0) / 100 * 1000
    
    print(f"Benchmark Results (average of 100 runs):")
    print(f"Without optimization: {slow_latency:.2f} ms / req")
    print(f"With tree_path_dependent: {fast_latency:.2f} ms / req")

if __name__ == "__main__":
    run_benchmark()
