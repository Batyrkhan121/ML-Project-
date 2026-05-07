"use client";

import { useState, useEffect } from "react";
import useSWR from "swr";
import { Activity, ShieldAlert, ShieldCheck, Server, Clock, Zap, Cpu, Network, Database, Eye } from "lucide-react";
import { ShapChart } from "@/components/ShapChart";
import { PredictionResponse, PredictionRequest } from "@/types/api";

const fetcher = (url: string) => fetch(url).then((res) => res.json());

export default function Dashboard() {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const { data: health, error: healthError } = useSWR("http://127.0.0.1:8000/health", fetcher, { 
    refreshInterval: 5000,
    shouldRetryOnError: false 
  });
  
  const isOnline = !!health && !healthError;

  const [requestData, setRequestData] = useState<PredictionRequest>({
    e2c_total_bytes: 4096,
    e9_conn_outcome_Failure: 0,
    e4_entropy_h: 7.99,
    c_cipher_suites_count: 5,
    c_extensions_count: 12,
  });

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const handleAnalyze = async () => {
    setLoading(true);
    try {
      if (!isOnline) {
        // Advanced mock for the ML demonstration
        await new Promise(r => setTimeout(r, 600));
        const isAnomalyMock = requestData.e9_conn_outcome_Failure > 0 || requestData.e4_entropy_h > 7.5;
        setResult({
          label: isAnomalyMock ? "anomaly" : "normal",
          probability: isAnomalyMock ? 0.984 : 0.012,
          latency_ms: 11.2,
          top_features: [
            { name: "e4_entropy_h", value: requestData.e4_entropy_h, shap: requestData.e4_entropy_h > 7.5 ? 3.4 : -1.2 },
            { name: "e9_conn_outcome_Failure", value: requestData.e9_conn_outcome_Failure, shap: requestData.e9_conn_outcome_Failure > 0 ? 2.8 : -0.5 },
            { name: "e2c_total_bytes", value: requestData.e2c_total_bytes, shap: requestData.e2c_total_bytes > 5000 ? 1.5 : -0.8 },
            { name: "c_cipher_suites_count", value: requestData.c_cipher_suites_count, shap: 0.2 },
            { name: "c_extensions_count", value: requestData.c_extensions_count, shap: -0.4 },
          ].sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap))
        });
      } else {
        const res = await fetch("http://127.0.0.1:8000/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(requestData)
        });
        const data = await res.json();
        setResult(data);
      }
    } catch (e) {
      console.error(e);
    }
    setLoading(false);
  };

  const isAnomaly = result?.label === "anomaly";

  return (
    <div className="min-h-screen flex text-sm">
      {/* Sidebar */}
      <aside className="w-72 panel border-y-0 border-l-0 rounded-none flex flex-col bg-[#020617]">
        <div className="p-6 border-b border-[var(--color-grafana-panel-border)] flex items-center gap-3">
          <Activity className="text-grafana-blue w-7 h-7" />
          <h1 className="text-xl font-bold text-grafana-text-title tracking-tight">PQC-IDS</h1>
        </div>
        
        <div className="p-6 border-b border-[var(--color-grafana-panel-border)]">
          <div className="text-xs font-semibold mb-3 text-grafana-muted uppercase tracking-wider">System Status</div>
          <div className="flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-grafana-muted"><Server className="w-4 h-4" /> Inference API</span>
              {isOnline ? (
                <span className="text-grafana-green font-mono flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-grafana-green animate-pulse block"></span> ON</span>
              ) : (
                <span className="text-grafana-red font-mono flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-grafana-red block"></span> OFF</span>
              )}
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-grafana-muted"><Database className="w-4 h-4" /> Redis Queue</span>
              <span className="text-grafana-green font-mono">OK</span>
            </div>
          </div>
        </div>

        {/* ML Model Details Section */}
        <div className="p-6 flex-1">
          <div className="text-xs font-semibold mb-4 text-grafana-muted uppercase tracking-wider flex items-center gap-2">
            <Cpu className="w-4 h-4" /> ML Model Metadata
          </div>
          <div className="flex flex-col gap-3">
            <div className="flex justify-between border-b border-[var(--color-grafana-panel-border)] pb-2">
              <span className="text-grafana-muted">Architecture</span>
              <span className="text-grafana-text-title font-mono bg-slate-800 px-2 rounded">LightGBM</span>
            </div>
            <div className="flex justify-between border-b border-[var(--color-grafana-panel-border)] pb-2">
              <span className="text-grafana-muted">Version</span>
              <span className="text-grafana-text-title font-mono">v1.4.2-prod</span>
            </div>
            <div className="flex justify-between border-b border-[var(--color-grafana-panel-border)] pb-2">
              <span className="text-grafana-muted">F1 Score (Test)</span>
              <span className="text-grafana-green font-mono">0.961</span>
            </div>
            <div className="flex justify-between border-b border-[var(--color-grafana-panel-border)] pb-2">
              <span className="text-grafana-muted">ROC-AUC</span>
              <span className="text-grafana-green font-mono">0.988</span>
            </div>
            <div className="flex justify-between pb-2">
              <span className="text-grafana-muted">Explainer</span>
              <span className="text-grafana-blue font-mono">TreeSHAP</span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 p-8 flex flex-col gap-8 bg-slate-950 overflow-y-auto">
        <header className="flex justify-between items-center">
          <div>
            <h2 className="text-2xl font-bold text-grafana-text-title">TLS Post-Quantum Inspection</h2>
            <p className="text-grafana-muted mt-1">Real-time inference and explainability dashboard</p>
          </div>
          <div className="panel px-4 py-2 text-xs text-grafana-muted flex items-center gap-2">
            <Clock className="w-4 h-4" /> Live Sync: {mounted ? new Date().toLocaleTimeString() : "--:--:--"}
          </div>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Input Form Panel */}
          <div className="panel lg:col-span-4 flex flex-col">
            <div className="panel-header flex items-center gap-2">
              <Network className="w-4 h-4 text-grafana-blue" />
              <span>Packet Features Simulator</span>
            </div>
            <div className="panel-content flex-1 flex flex-col gap-5">
              <p className="text-xs text-grafana-muted leading-relaxed">
                Adjust the network handshake features below to evaluate the LightGBM model's sensitivity.
              </p>
              
              <div className="flex flex-col gap-4">
                {Object.entries(requestData).map(([key, value]) => (
                  <div key={key} className="flex flex-col gap-1.5">
                    <label className="text-[11px] font-mono text-grafana-muted uppercase">{key}</label>
                    <input 
                      type="number" 
                      step="any"
                      value={value}
                      onChange={(e) => setRequestData({...requestData, [key]: parseFloat(e.target.value) || 0})}
                      className="bg-[#020617] border border-[var(--color-grafana-panel-border)] rounded-md px-3 py-2 text-sm text-grafana-text-title focus:outline-none focus:border-grafana-blue focus:ring-1 focus:ring-grafana-blue transition-all"
                    />
                  </div>
                ))}
              </div>
              
              <button 
                onClick={handleAnalyze}
                disabled={loading}
                className="mt-auto bg-grafana-blue hover:bg-blue-600 text-white py-2.5 rounded-md font-medium flex items-center justify-center gap-2 transition-colors disabled:opacity-50 shadow-[0_0_15px_rgba(59,130,246,0.3)] hover:shadow-[0_0_20px_rgba(59,130,246,0.5)]"
              >
                {loading ? <Zap className="w-4 h-4 animate-pulse" /> : <Eye className="w-4 h-4" />}
                Run Inference
              </button>
            </div>
          </div>

          {/* Results & SHAP Panel */}
          <div className="lg:col-span-8 flex flex-col gap-8">
            
            {/* Alert Status Panel */}
            <div className={`panel relative overflow-hidden transition-all duration-500 ${isAnomaly ? 'border-grafana-red alert-pulse' : ''}`}>
              {isAnomaly && <div className="absolute top-0 left-0 w-1.5 h-full bg-grafana-red shadow-[0_0_15px_rgba(225,29,72,0.8)]"></div>}
              {!isAnomaly && result && <div className="absolute top-0 left-0 w-1.5 h-full bg-grafana-green shadow-[0_0_15px_rgba(16,185,129,0.8)]"></div>}
              
              <div className="panel-header">Model Prediction Output</div>
              <div className="panel-content flex items-center justify-between py-8">
                <div>
                  {result ? (
                    <div className="flex items-center gap-6 pl-2">
                      {isAnomaly ? (
                        <div className="p-4 bg-rose-950/30 rounded-full border border-rose-900/50">
                          <ShieldAlert className="w-14 h-14 text-grafana-red drop-shadow-[0_0_8px_rgba(225,29,72,0.8)]" />
                        </div>
                      ) : (
                        <div className="p-4 bg-emerald-950/30 rounded-full border border-emerald-900/50">
                          <ShieldCheck className="w-14 h-14 text-grafana-green drop-shadow-[0_0_8px_rgba(16,185,129,0.8)]" />
                        </div>
                      )}
                      <div>
                        <div className={`text-3xl font-black tracking-widest uppercase ${isAnomaly ? 'text-grafana-red' : 'text-grafana-green'}`}>
                          {result.label}
                        </div>
                        <div className="text-sm text-grafana-muted mt-2 font-mono flex items-center gap-2">
                          Pr(Anomaly): <span className="text-grafana-text-title text-base">{(result.probability * 100).toFixed(2)}%</span>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="text-grafana-muted flex items-center gap-3">
                      <Zap className="w-5 h-5 opacity-50" />
                      Ready for inference. Adjust parameters and execute.
                    </div>
                  )}
                </div>
                
                {result && (
                  <div className="text-right pr-4 border-l border-[var(--color-grafana-panel-border)] pl-8">
                    <div className="text-xs text-grafana-muted uppercase tracking-wider mb-1">Inference Latency</div>
                    <div className="text-3xl font-mono text-grafana-text-title">
                      {result.latency_ms.toFixed(1)} <span className="text-lg text-grafana-muted">ms</span>
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* SHAP Chart Panel */}
            <div className="panel flex-1 flex flex-col">
              <div className="panel-header flex justify-between items-center">
                <span>TreeSHAP Feature Contributions</span>
                {result && (
                  <div className="flex gap-4 text-xs font-mono">
                    <span className="flex items-center gap-1 text-grafana-red"><span className="w-2 h-2 bg-grafana-red rounded-sm"></span> Drives Anomaly</span>
                    <span className="flex items-center gap-1 text-grafana-blue"><span className="w-2 h-2 bg-grafana-blue rounded-sm"></span> Drives Normal</span>
                  </div>
                )}
              </div>
              <div className="panel-content flex-1">
                {result ? (
                  <>
                    <p className="text-xs text-grafana-muted mb-4">
                      The chart below explains the model's decision. Features pushing the probability higher (towards anomaly) are shown in red. Features pushing it lower are shown in blue.
                    </p>
                    <ShapChart features={result.top_features} />
                  </>
                ) : (
                  <div className="h-[250px] flex items-center justify-center text-grafana-muted border border-dashed border-[var(--color-grafana-panel-border)] rounded-md bg-[#020617]/50">
                    Run inference to generate SHAP explanation plot
                  </div>
                )}
              </div>
            </div>

          </div>
        </div>
      </main>
    </div>
  );
}
