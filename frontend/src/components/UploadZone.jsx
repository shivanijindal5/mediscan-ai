import React, { useState, useRef } from 'react';
import { UploadCloud, Image as ImageIcon, Sparkles, X, FileCheck, Layers } from 'lucide-react';

export default function UploadZone({ onImageSelected, onAnalyze, selectedFile, previewUrl, isAnalyzing }) {
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const processFile = (file) => {
    if (!file.type.startsWith('image/')) {
      alert('Please upload a valid radiograph image (PNG or JPEG format).');
      return;
    }
    onImageSelected(file);
  };

  const loadSample = async (samplePath, filename) => {
    try {
      const resp = await fetch(samplePath);
      const blob = await resp.blob();
      const file = new File([blob], filename, { type: 'image/png' });
      onImageSelected(file);
    } catch (e) {
      console.error('Error loading sample:', e);
    }
  };

  return (
    <div className="w-full max-w-4xl mx-auto">
      {!previewUrl ? (
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`border-2 border-dashed rounded-2xl p-8 sm:p-12 text-center transition cursor-pointer ${
            isDragOver
              ? 'border-cyan-400 bg-cyan-950/20'
              : 'border-slate-800 bg-slate-900/40 hover:border-slate-700 hover:bg-slate-900/60'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png, image/jpeg, image/jpg"
            onChange={handleFileChange}
            className="hidden"
          />
          <div className="w-16 h-16 rounded-2xl bg-cyan-500/10 border border-cyan-500/20 text-cyan-400 flex items-center justify-center mx-auto mb-4">
            <UploadCloud className="w-8 h-8" />
          </div>
          <h3 className="text-lg font-semibold text-white mb-1">
            Drop your Chest X-ray here, or <span className="text-cyan-400 underline decoration-cyan-500/50">browse files</span>
          </h3>
          <p className="text-xs text-slate-400 max-w-sm mx-auto mb-6">
            Supports standardized DICOM exports, high-resolution PNG, and JPEG formats (up to 15MB)
          </p>

          <div className="pt-4 border-t border-slate-800/80 flex flex-wrap items-center justify-center gap-2">
            <span className="text-xs text-slate-500 mr-2 flex items-center gap-1">
              <Layers className="w-3.5 h-3.5" /> Quick Demo Scans:
            </span>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                loadSample('/samples/sample_cardiomegaly.png', 'cardiomegaly_sample.png');
              }}
              className="text-xs px-2.5 py-1 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition"
            >
              Cardiomegaly Pattern
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                loadSample('/samples/sample_effusion.png', 'effusion_sample.png');
              }}
              className="text-xs px-2.5 py-1 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition"
            >
              Pleural Effusion Pattern
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                loadSample('/samples/sample_nodule.png', 'nodule_sample.png');
              }}
              className="text-xs px-2.5 py-1 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition"
            >
              Nodule Pattern
            </button>
          </div>
        </div>
      ) : (
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-6 shadow-xl">
          <div className="flex flex-col md:flex-row gap-6 items-center">
            <div className="relative group w-full md:w-64 h-64 bg-slate-950 rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center shrink-0">
              <img
                src={previewUrl}
                alt="Selected Chest X-ray"
                className="w-full h-full object-contain"
              />
              {!isAnalyzing && (
                <button
                  onClick={() => onImageSelected(null)}
                  className="absolute top-2 right-2 p-1.5 rounded-lg bg-slate-900/80 hover:bg-rose-900/80 text-slate-300 hover:text-white border border-slate-700 transition"
                  title="Remove image"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>

            <div className="flex-1 w-full flex flex-col justify-between">
              <div>
                <div className="flex items-center space-x-2 text-xs font-semibold text-cyan-400 mb-1">
                  <FileCheck className="w-4 h-4" />
                  <span>Radiograph Loaded & Validated</span>
                </div>
                <h3 className="text-base font-medium text-white truncate max-w-md">
                  {selectedFile?.name || 'Uploaded X-ray'}
                </h3>
                <p className="text-xs text-slate-400 mt-1">
                  Size: {(selectedFile?.size / 1024).toFixed(1)} KB • Target: 14 Multi-Label Pathologies (NIH ChestX-ray14)
                </p>
              </div>

              <div className="mt-6 flex flex-wrap gap-3">
                <button
                  onClick={onAnalyze}
                  disabled={isAnalyzing}
                  className="flex-1 sm:flex-none flex items-center justify-center space-x-2 px-6 py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-semibold text-sm shadow-lg shadow-cyan-500/20 disabled:opacity-50 transition cursor-pointer"
                >
                  <Sparkles className="w-4 h-4 text-slate-950" />
                  <span>{isAnalyzing ? 'Analyzing Pathologies...' : 'Analyze with AI'}</span>
                </button>

                <button
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isAnalyzing}
                  className="px-4 py-3 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-300 transition"
                >
                  Change Image
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png, image/jpeg, image/jpg"
                  onChange={handleFileChange}
                  className="hidden"
                />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
