import React, { useState, useEffect } from 'react';
import { Loader2, CheckCircle2, Circle } from 'lucide-react';

const steps = [
  'Validating radiograph & aspect ratio...',
  'Normalizing tensor (224x224 RGB)...',
  'Executing DenseNet-121 forward pass...',
  'Computing 14 multi-label sigmoid probabilities...',
  'Extracting Grad-CAM activation heatmaps...'
];

export default function AnalysisLoading() {
  const [currentStep, setCurrentStep] = useState(0);

  useEffect(() => {
    const timer = setInterval(() => {
      setCurrentStep((prev) => (prev < steps.length - 1 ? prev + 1 : prev));
    }, 450);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="w-full max-w-xl mx-auto my-8 p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-2xl backdrop-blur-md">
      <div className="flex items-center space-x-3 mb-6">
        <Loader2 className="w-6 h-6 text-cyan-400 animate-spin" />
        <div>
          <h3 className="text-base font-semibold text-white">Running Research Prototype Analysis</h3>
          <p className="text-xs text-slate-400">Processing on PyTorch DenseNet-121 Architecture</p>
        </div>
      </div>

      <div className="space-y-3">
        {steps.map((text, idx) => {
          const isDone = idx < currentStep;
          const isCurrent = idx === currentStep;
          return (
            <div
              key={idx}
              className={`flex items-center space-x-3 text-xs transition-colors duration-300 ${
                isDone ? 'text-slate-400' : isCurrent ? 'text-cyan-300 font-medium' : 'text-slate-600'
              }`}
            >
              {isDone ? (
                <CheckCircle2 className="w-4 h-4 text-cyan-400 shrink-0" />
              ) : isCurrent ? (
                <div className="w-4 h-4 rounded-full border-2 border-cyan-400 border-t-transparent animate-spin shrink-0" />
              ) : (
                <Circle className="w-4 h-4 text-slate-700 shrink-0" />
              )}
              <span>{text}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
