from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import shap

from pqc_ids.serving.schemas import TopFeature


class Explainer:
    def __init__(
        self,
        pipeline: Any,
        model: Any,
        raw_feature_names: list[str],
        transformed_feature_names: list[str],
    ) -> None:
        self.pipeline = pipeline
        self.model = model
        self.raw_feature_names = raw_feature_names
        self.transformed_feature_names = transformed_feature_names

        # Optimization: Use tree_path_dependent for lower latency
        self.explainer = shap.TreeExplainer(
            self.model.base_estimator, feature_perturbation="tree_path_dependent"
        )

        self.idx_to_name = {}
        self.idx_to_orig_key = {}
        for i, name in enumerate(transformed_feature_names):
            if name.startswith("na_indicator__missingindicator_"):
                orig_col = name.replace("na_indicator__missingindicator_", "")
                self.idx_to_name[i] = f"{orig_col} (was_missing)"
                self.idx_to_orig_key[i] = orig_col
            else:
                orig_col = name
                for prefix in ("na_imputed__", "cont_rest__", "binary__"):
                    if name.startswith(prefix):
                        orig_col = name[len(prefix) :]
                        break
                self.idx_to_name[i] = orig_col
                self.idx_to_orig_key[i] = orig_col

    def explain(self, raw_payload: dict[str, Any], top_k: int = 3) -> list[TopFeature]:
        clean = {k: (float("nan") if v is None else v) for k, v in raw_payload.items()}
        df = pd.DataFrame([clean])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x_transformed = self.pipeline.transform(df).values

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_vals = self.explainer.shap_values(x_transformed)

        sv = np.array(shap_vals[1][0]) if isinstance(shap_vals, list) else np.array(shap_vals[0])

        top_idx = np.argsort(np.abs(sv))[::-1][:top_k]

        results = []
        for i in top_idx:
            orig_key = self.idx_to_orig_key[i]
            orig_val = raw_payload.get(orig_key)
            val = None if orig_val is None else float(orig_val)

            results.append(
                TopFeature(
                    name=self.idx_to_name[i],
                    value=None if val is None else round(val, 6),
                    shap=round(float(sv[i]), 6),
                )
            )
        return results

    def explain_batch(
        self, x_transformed: np.ndarray, raw_payloads: list[dict[str, Any]], top_k: int = 3
    ) -> list[list[TopFeature]]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_vals = self.explainer.shap_values(x_transformed)

        sv_matrix = np.array(shap_vals[1]) if isinstance(shap_vals, list) else np.array(shap_vals)

        batch_results = []
        for i, sv in enumerate(sv_matrix):
            top_idx = np.argsort(np.abs(sv))[::-1][:top_k]
            results = []
            for j in top_idx:
                orig_key = self.idx_to_orig_key[j]
                orig_val = raw_payloads[i].get(orig_key)
                val = None if orig_val is None else float(orig_val)

                results.append(
                    TopFeature(
                        name=self.idx_to_name[j],
                        value=None if val is None else round(val, 6),
                        shap=round(float(sv[j]), 6),
                    )
                )
            batch_results.append(results)
        return batch_results
