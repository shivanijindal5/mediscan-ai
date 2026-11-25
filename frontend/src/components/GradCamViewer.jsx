import React, { useState } from 'react';
import { Eye, Layers, Sparkles, HelpCircle, RefreshCw } from 'lucide-react';

export default function GradCamViewer({ originalUrl, gradcamUrl, explainedFinding, allFindings, onExplainDisease, isLoadingExplain, gradcamModel }) {
  const [viewMode, setViewMode] = useState('side-by-side'); // 'side-by-side' | 'overlay' | 'original'

  return (
    <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-800">
        <div>
          <div className="flex items-center space-x-2">
            <Sparkles className="w-4 h-4 text-cyan-400" />
            <h3 className="text-base font-semibold text-white">
              Explainable AI (Grad-CAM Visual Attention)
            </h3>
            {gradcamModel && (
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-cyan-400 border border-slate-700">
                Visualized Model: {gradcamModel}
              </span>
            )}
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            Class Activation Mapping highlights anatomical regions contributing strongly to the prediction.
          </p>
        </div>

        {/* View Mode Switcher */}
        <div className="flex items-center space-x-1 bg-slate-950 p-1 rounded-xl border border-slate-800 text-xs">
          <button
            onClick={() => setViewMode('side-by-side')}
            className={`px-3 py-1.5 rounded-lg font-medium transition cursor-pointer ${
              viewMode === 'side-by-side'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Side-by-Side
          </button>
          <button
            onClick={() => setViewMode('overlay')}
            className={`px-3 py-1.5 rounded-lg font-medium transition cursor-pointer ${
              viewMode === 'overlay'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Heatmap Only
          </button>
          <button
            onClick={() => setViewMode('original')}
            className={`px-3 py-1.5 rounded-lg font-medium transition cursor-pointer ${
              viewMode === 'original'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Original
          </button>
        </div>
      </div>

      {/* Target Disease Selector for Grad-CAM */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-950/60 p-3 rounded-xl border border-slate-800 text-xs">
        <div className="flex items-center space-x-2">
          <span className="text-slate-400">Visualizing Activation for:</span>
          <span className="px-2.5 py-1 rounded-md bg-cyan-500/10 text-cyan-300 font-semibold border border-cyan-500/20">
            {explainedFinding}
          </span>
        </div>

        <div className="flex items-center space-x-2">
          <span className="text-slate-500">Explain another finding:</span>
          <select
            onChange={(e) => onExplainDisease(e.target.value)}
            disabled={isLoadingExplain}
            value={explainedFinding}
            className="bg-slate-900 border border-slate-700 text-slate-200 rounded-lg px-2.5 py-1 text-xs focus:outline-none focus:border-cyan-500 cursor-pointer"
          >
            {allFindings.map((f) => (
              <option key={f.raw_label} value={f.label}>
                {f.label} ({f.percentage}%)
              </option>
            ))}
          </select>
          {isLoadingExplain && <RefreshCw className="w-3.5 h-3.5 text-cyan-400 animate-spin" />}
        </div>
      </div>

      {/* Visual Canvas Area */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-center justify-center">
        {(viewMode === 'side-by-side' || viewMode === 'original') && (
          <div className={`space-y-2 ${viewMode === 'original' ? 'md:col-span-2 max-w-md mx-auto' : ''}`}>
            <span className="text-xs font-semibold text-slate-400 flex items-center gap-1.5">
              <Eye className="w-3.5 h-3.5 text-slate-500" />
              Original Radiograph
            </span>
            <div className="aspect-square bg-slate-950 rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center">
              <img
                src={originalUrl}
                alt="Original Radiograph"
                className="w-full h-full object-contain"
              />
            </div>
          </div>
        )}

        {(viewMode === 'side-by-side' || viewMode === 'overlay') && (
          <div className={`space-y-2 ${viewMode === 'overlay' ? 'md:col-span-2 max-w-md mx-auto' : ''}`}>
            <span className="text-xs font-semibold text-cyan-400 flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-cyan-400" />
              Grad-CAM Heatmap Overlay ({explainedFinding})
            </span>
            <div className="aspect-square bg-slate-950 rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center relative">
              <img
                src={gradcamUrl}
                alt={`Grad-CAM Overlay for ${explainedFinding}`}
                className="w-full h-full object-contain"
              />
            </div>
          </div>
        )}
      </div>

      {/* Interpretation Guide */}
      <div className="p-3.5 rounded-xl bg-slate-950/40 border border-slate-800/80 flex items-start space-x-2.5 text-xs text-slate-400">
        <HelpCircle className="w-4 h-4 text-slate-500 shrink-0 mt-0.5" />
        <p>
          <strong className="text-slate-300">How to interpret Grad-CAM:</strong> Warm red/yellow hues correspond to localized feature maps in the final convolutional layer that exerted highest influence on the classification score. Cooler blue areas had minimal diagnostic weight.
        </p>
      </div>
    </div>
  );
}
