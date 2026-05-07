export interface FeatureSHAP {
  name: string;
  value: number;
  shap: number;
}

export interface PredictionResponse {
  label: "normal" | "anomaly";
  probability: number;
  top_features: FeatureSHAP[];
  latency_ms: number;
}

export interface PredictionRequest {
  e2c_total_bytes: number;
  e9_conn_outcome_Failure: number;
  e4_entropy_h: number;
  c_cipher_suites_count: number;
  c_extensions_count: number;
}
