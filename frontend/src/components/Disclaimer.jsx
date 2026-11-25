import React from 'react';
import { AlertCircle, ShieldAlert } from 'lucide-react';

export default function Disclaimer() {
  return (
    <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-3.5 flex items-start space-x-3 text-xs text-amber-200/95 max-w-4xl mx-auto my-4 shadow-sm">
      <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
      <div>
        <div className="font-bold text-amber-300 uppercase tracking-wide mb-0.5">
          Notice: For Educational Purposes Only — Not for Diagnosis
        </div>
        <div>
          MediScan AI is an educational and research prototype developed for academic demonstration of multi-label deep learning and explainable Grad-CAM saliency mapping. It is not a certified medical device and must never be used for primary diagnostic interpretation or clinical decision making.
        </div>
      </div>
    </div>
  );
}
