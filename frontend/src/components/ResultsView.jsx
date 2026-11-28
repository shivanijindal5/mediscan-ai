import React, { useState } from 'react';
import { AlertTriangle, CheckCircle, Sliders, Filter, Clock, BarChart3, ChevronDown, ChevronUp, Layers, Info } from 'lucide-react';

export default function ResultsView({ result, threshold, onThresholdChange }) {
  const [showAll, setShowAll] = useState(false);
  const [showBreakdown, setShowBreakdown] = useState(false);
  const {
    top_prediction,
    predictions = [],
    inference_time_ms,
    has_findings,
    low_confidence,
    input_quality,
    warnings = [],
    model_info,
    threshold_type,
    per_class_thresholds_active,
  } = result;

  const isRejected = input_quality && input_quality.accepted === false;
  const filteredPredictions = showAll
    ? predictions
    : predictions.filter((p) => (per_class_thresholds_active ? p.is_detected : p.confidence >= threshold));

  const isNormalScan = isRejected || top_prediction.raw_label === 'No_Finding' || !has_findings;

  const getRiskColor = (risk) => {
    switch (risk) {
      case 'High':
        return 'text-rose-400 bg-rose-500/10 border-rose-500/20';
      case 'Moderate':
        return 'text-amber-400 bg-amber-500/10 border-amber-500/20';
      default:
        return 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20';
    }
  };

  const getBarColor = (confidence) => {
    if (confidence >= 0.70) return 'bg-gradient-to-r from-rose-500 to-amber-500';
    if (confidence >= 0.50) return 'bg-gradient-to-r from-amber-500 to-cyan-500';
    return 'bg-slate-700';
  };

  return (
    <div className="space-y-6">
      {/* Input Quality / Warning Banner */}
      {isRejected && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-200 text-xs space-y-1.5">
          <div className="font-bold flex items-center gap-2 text-rose-400 text-sm">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            Input Rejected — Not a Valid Chest Radiograph
          </div>
          <ul className="list-disc pl-5 space-y-0.5 text-rose-200/90">
            {(input_quality?.reasons || []).map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
          <p className="text-[11px] text-rose-300/70 pt-1">{input_quality?.limitations}</p>
        </div>
      )}

      {!isRejected && warnings.length > 0 && (
        <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-200 text-xs space-y-1">
          <div className="font-semibold flex items-center gap-2 text-amber-400">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            {low_confidence ? 'Low-Confidence / Weak Predictions' : 'Input Quality Warning'}
          </div>
          <ul className="list-disc pl-5 space-y-0.5">
            {warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Top Finding / Normal Card */}
      <div className={`p-6 rounded-2xl bg-gradient-to-br from-slate-900 via-slate-900 to-slate-950 border shadow-xl ${
        isNormalScan ? 'border-emerald-500/30' : 'border-slate-800'
      }`}>
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-800">
          <div>
            <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold flex items-center gap-1.5">
              <BarChart3 className="w-4 h-4 text-cyan-400" />
              Primary Model Impression (Research Prototype)
            </span>
            <h2 className="text-2xl font-bold text-white mt-1 flex items-center gap-2">
              {isNormalScan && <CheckCircle className="w-6 h-6 text-emerald-400 shrink-0" />}
              {top_prediction.label}
            </h2>
            {isNormalScan && top_prediction.highest_pathology && (
              <p className="text-xs text-slate-400 mt-1">
                Highest sub-threshold pathology: <strong className="text-cyan-400 font-mono">{top_prediction.highest_pathology}</strong>
              </p>
            )}
          </div>

          <div className="flex items-center space-x-3">
            <span className={`px-3 py-1 rounded-full text-xs font-semibold border ${
              isNormalScan ? 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20' : getRiskColor(top_prediction.risk_level)
            }`}>
              {isNormalScan ? 'Normal Study / Below Cutoff' : `${top_prediction.risk_level} Risk Finding`}
            </span>
            <div className="text-right">
              <div className="text-2xl font-black font-mono text-cyan-400">
                {top_prediction.percentage}%
              </div>
              <span className="text-[10px] text-slate-500 uppercase tracking-wider">
                {isNormalScan ? 'Highest Finding Score' : 'Ensemble Confidence'}
              </span>
            </div>
          </div>
        </div>

        <div className="pt-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-400">
          <div className="flex items-center space-x-4">
            <span className="flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-slate-500" />
              Inference Latency: <strong className="text-slate-300 font-mono">{inference_time_ms}ms</strong>
            </span>
            <span className="flex items-center gap-1">
              {has_findings ? (
                <span className="text-amber-400 flex items-center gap-1">
                  <AlertTriangle className="w-3.5 h-3.5" /> Positive Findings Detected
                </span>
              ) : (
                <span className="text-emerald-400 flex items-center gap-1">
                  <CheckCircle className="w-3.5 h-3.5" /> All Pathologies Below Threshold
                </span>
              )}
            </span>
          </div>

          {/* Decision Threshold Slider */}
          <div className="flex items-center space-x-3 bg-slate-950/60 px-3 py-1.5 rounded-lg border border-slate-800">
            <Sliders className="w-3.5 h-3.5 text-cyan-400" />
            <span className="text-slate-400" title="Decision cutoff threshold">
              Decision Cutoff:
            </span>
            <input
              type="range"
              min="0.20"
              max="0.80"
              step="0.05"
              value={threshold}
              onChange={(e) => onThresholdChange(parseFloat(e.target.value))}
              className="w-24 accent-cyan-400 cursor-pointer"
            />
            <span className="text-cyan-400 font-mono font-semibold text-xs">
              {(threshold * 100).toFixed(0)}%
            </span>
          </div>
        </div>

        {/* Ensemble Weight Indicator & Model Info */}
        <div className="mt-4 pt-3 border-t border-slate-800/80 space-y-1.5 text-[11px] text-slate-500">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="flex items-center gap-1">
              <Layers className="w-3.5 h-3.5 text-cyan-400" />
              {model_info?.ensemble || 'Active Ensemble: 60% DenseNet-121 (NIH) + 40% ResNet-50 (Multi-CXR) | EfficientNet-B0: Disabled'}
            </span>
            {!isRejected && (
              <button
                onClick={() => setShowBreakdown(!showBreakdown)}
                className="text-cyan-400 hover:text-cyan-300 flex items-center gap-1 cursor-pointer"
              >
                {showBreakdown ? 'Hide Model Breakdown' : 'View Constituent Model Breakdown'}
                {showBreakdown ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
              </button>
            )}
          </div>
          {model_info && (
            <div className="text-[10px] text-slate-500 flex flex-wrap items-center justify-between gap-2">
              <span>{model_info.training_data}</span>
              <span className="font-mono text-slate-400">Threshold mode: {threshold_type}</span>
            </div>
          )}
        </div>
      </div>

      {/* Disease Probabilities Breakdown */}
      {!isRejected && (
      <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Filter className="w-4 h-4 text-cyan-400" />
            Multi-Label Disease Probabilities (14 Official NIH ChestX-ray14 Pathologies)
          </h3>
          <button
            onClick={() => setShowAll(!showAll)}
            className="text-xs px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-cyan-400 border border-slate-700 transition"
          >
            {showAll ? 'Show Only Above Threshold' : 'Show All 14 Pathologies'}
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {filteredPredictions.map((pred) => {
            const isSignificant = pred.confidence >= threshold;
            return (
              <div
                key={pred.raw_label}
                className={`p-3 rounded-xl border transition ${
                  isSignificant
                    ? 'bg-slate-950/80 border-slate-700 shadow-sm'
                    : 'bg-slate-950/30 border-slate-800/60 opacity-60'
                }`}
              >
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className={`font-medium ${isSignificant ? 'text-slate-200' : 'text-slate-400'}`}>
                    {pred.label}
                  </span>
                  <span className="font-mono text-cyan-400 font-semibold">
                    {pred.percentage}%
                  </span>
                </div>
                <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${getBarColor(pred.confidence)}`}
                    style={{ width: `${Math.max(pred.percentage, 2)}%` }}
                  />
                </div>

                {/* Individual Model Breakdown */}
                {showBreakdown && pred.model_breakdown && (
                  <div className="mt-2.5 pt-2 border-t border-slate-800/80 flex items-center justify-between text-[10px] text-slate-500 font-mono">
                    <span>DenseNet-121: {pred.model_breakdown.densenet121}%</span>
                    <span>ResNet-50: {pred.model_breakdown.resnet50}%</span>
                    <span className="text-slate-600">EfficientNet: Disabled</span>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
      )}

      {/* Prominent Educational Notice & Input Gate Limitation */}
      <div className="flex flex-col gap-1.5 p-3 rounded-xl bg-slate-900 border border-slate-800 text-[11px] text-slate-400 text-center">
        <div className="flex items-center gap-2 justify-center">
          <Info className="w-4 h-4 text-cyan-400 shrink-0" />
          <span>NOTICE: For educational and research demonstration purposes only. Not certified for medical diagnosis or clinical use.</span>
        </div>
        {input_quality?.limitations && (
          <span className="text-[10px] text-slate-500">{input_quality.limitations}</span>
        )}
      </div>
    </div>
  );
}
