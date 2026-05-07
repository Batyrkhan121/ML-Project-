"use client";

import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, CartesianGrid, ReferenceLine } from 'recharts';
import { FeatureSHAP } from '@/types/api';

interface ShapChartProps {
  features: FeatureSHAP[];
}

export function ShapChart({ features }: ShapChartProps) {
  // Map SHAP values for Recharts
  const chartData = features.map(f => ({
    name: f.name,
    shap: f.shap,
    // We display absolute magnitude for the bar size, but color it based on direction
    absShap: Math.abs(f.shap),
    color: f.shap > 0 ? "var(--color-grafana-red)" : "var(--color-grafana-blue)"
  }));

  // Find max absolute shap to center the axis
  const maxShap = Math.max(...chartData.map(d => d.absShap));

  return (
    <div className="w-full h-[280px] mt-2">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={chartData}
          layout="vertical"
          margin={{ top: 10, right: 30, left: 160, bottom: 20 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="var(--color-grafana-panel-border)" horizontal={false} />
          
          <XAxis 
            type="number" 
            domain={[-maxShap * 1.2, maxShap * 1.2]} 
            stroke="var(--color-grafana-muted)" 
            tick={{fill: 'var(--color-grafana-muted)', fontSize: 12}} 
            label={{ value: 'SHAP Value (Impact on Prediction)', position: 'bottom', fill: 'var(--color-grafana-muted)', fontSize: 12, dy: 10 }}
          />
          
          <YAxis 
            dataKey="name" 
            type="category" 
            stroke="var(--color-grafana-muted)" 
            tick={{fill: 'var(--color-grafana-text)', fontSize: 12, fontFamily: 'monospace'}}
            width={150}
          />
          
          <Tooltip 
            cursor={{fill: 'rgba(255, 255, 255, 0.02)'}}
            contentStyle={{ 
              backgroundColor: 'var(--color-grafana-panel)', 
              border: '1px solid var(--color-grafana-panel-border)', 
              color: 'var(--color-grafana-text-title)',
              borderRadius: '8px',
              fontFamily: 'monospace'
            }}
            formatter={(value: number, name: string, props: any) => [
              <span key="shap-val" style={{ color: props.payload.color }}>
                {props.payload.shap > 0 ? '+' : ''}{props.payload.shap.toFixed(4)}
              </span>, 
              "SHAP"
            ]}
          />
          
          <ReferenceLine x={0} stroke="var(--color-grafana-text)" strokeDasharray="3 3" />
          
          <Bar dataKey="shap" radius={[4, 4, 4, 4]} barSize={24}>
            {chartData.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
