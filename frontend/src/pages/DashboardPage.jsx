import React, { useState, useEffect } from 'react';
import Navbar from '../components/Navbar';
import Disclaimer from '../components/Disclaimer';
import UploadZone from '../components/UploadZone';
import AnalysisLoading from '../components/AnalysisLoading';
import ResultsView from '../components/ResultsView';
import GradCamViewer from '../components/GradCamViewer';
import HistoryDrawer from '../components/HistoryDrawer';
import { AlertCircle, RotateCcw } from 'lucide-react';
import { apiFetch } from '../api/client';

export default function DashboardPage() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isLoadingExplain, setIsLoadingExplain] = useState(false);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [threshold, setThreshold] = useState(0.50);
  const [useThresholdOverride, setUseThresholdOverride] = useState(false);
  const [isOnline, setIsOnline] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [history, setHistory] = useState(() => {
    try {
      const saved = localStorage.getItem('mediscan_history');
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  // Check Backend Health
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const resp = await apiFetch('/api/health');
        if (resp.ok) {
          const data = await resp.json();
          setIsOnline(Boolean(data.ensemble_ready || data.model_loaded));
        } else {
          setIsOnline(false);
        }
      } catch {
        setIsOnline(false);
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 10000);
    return () => clearInterval(interval);
  }, []);

  const handleImageSelected = (file) => {
    setErrorMsg(null);
    if (!file) {
      setSelectedFile(null);
      setPreviewUrl(null);
      setAnalysisResult(null);
      return;
    }
    setSelectedFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    setAnalysisResult(null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setErrorMsg(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const path = useThresholdOverride
        ? `/api/predict?threshold=${threshold}`
        : `/api/predict`;
      const resp = await apiFetch(path, {
        method: 'POST',
        body: formData,
      });

      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || 'Inference processing failed.');
      }

      const data = await resp.json();
      setAnalysisResult(data);

      // Save to History (kept in localStorage for this phase)
      const newHistoryItem = {
        id: Date.now().toString(),
        timestamp: new Date().toISOString(),
        fileName: selectedFile.name,
        topFinding: data.top_prediction.label,
        topConfidence: data.top_prediction.percentage,
        result: data,
        previewUrl: previewUrl,
      };

      const updatedHistory = [newHistoryItem, ...history.slice(0, 19)];
      setHistory(updatedHistory);
      localStorage.setItem('mediscan_history', JSON.stringify(updatedHistory));
    } catch (err) {
      setErrorMsg(err.message || 'Unable to communicate with the MediScan AI backend.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleExplainDisease = async (diseaseLabel) => {
    if (!selectedFile || !analysisResult) return;
    setIsLoadingExplain(true);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const resp = await apiFetch(
        `/api/predict?threshold=${threshold}&target_class=${encodeURIComponent(diseaseLabel)}`,
        {
          method: 'POST',
          body: formData,
        }
      );

      if (resp.ok) {
        const data = await resp.json();
        setAnalysisResult((prev) => ({
          ...prev,
          gradcam_image: data.gradcam_image,
          explained_finding: data.explained_finding,
        }));
      }
    } catch (e) {
      console.error('Failed to regenerate Grad-CAM for disease:', e);
    } finally {
      setIsLoadingExplain(false);
    }
  };

  const handleSelectHistoryItem = (item) => {
    setAnalysisResult(item.result);
    setPreviewUrl(item.previewUrl || '/samples/sample_cardiomegaly.png');
    setSelectedFile({ name: item.fileName, size: 250000 });
  };

  const handleClearHistory = () => {
    setHistory([]);
    localStorage.removeItem('mediscan_history');
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-cyan-500 selection:text-slate-950">
      <Navbar
        onToggleHistory={() => setHistoryOpen(!historyOpen)}
        historyCount={history.length}
        isOnline={isOnline}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        <Disclaimer />

        {/* Hero Section */}
        <div className="text-center space-y-2 max-w-2xl mx-auto">
          <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/20 text-cyan-400 text-xs font-semibold">
            <span>Research Ensemble: DenseNet-121 (60%, NIH) + ResNet-50 (40%, Multi-CXR) | EfficientNet (Disabled)</span>
          </div>
          <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-white">
            Multi-Disease Chest X-Ray Research Prototype
          </h1>
          <p className="text-sm text-slate-400">
            Upload a chest radiograph to evaluate against 14 NIH ChestX-ray14 pathologies using pretrained TorchXRayVision models with Grad-CAM attention mapping.
          </p>
        </div>

        {/* Error Alert */}
        {errorMsg && (
          <div className="max-w-4xl mx-auto p-4 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 flex items-center justify-between text-xs">
            <div className="flex items-center space-x-2">
              <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
              <span>{errorMsg}</span>
            </div>
            <button
              onClick={() => setErrorMsg(null)}
              className="text-slate-400 hover:text-white"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Upload Zone */}
        <UploadZone
          selectedFile={selectedFile}
          previewUrl={previewUrl}
          onImageSelected={handleImageSelected}
          onAnalyze={handleAnalyze}
          isAnalyzing={isAnalyzing}
        />

        {/* Progress Loading */}
        {isAnalyzing && <AnalysisLoading />}

        {/* Results & Grad-CAM Section */}
        {analysisResult && !isAnalyzing && (
          <div className="space-y-8 max-w-4xl mx-auto">
            <div className="flex items-center justify-between">
              <h2 className="text-xl font-bold text-white tracking-tight">
                Model Output &amp; Attention Mapping (Research Prototype)
              </h2>
              <button
                onClick={() => {
                  setAnalysisResult(null);
                  setSelectedFile(null);
                  setPreviewUrl(null);
                }}
                className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium border border-slate-700 transition cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>New Analysis</span>
              </button>
            </div>

            <ResultsView
              result={analysisResult}
              threshold={threshold}
              onThresholdChange={(val) => {
                setThreshold(val);
                setUseThresholdOverride(true);
              }}
            />

            {analysisResult.input_quality?.accepted !== false && (
              <GradCamViewer
                originalUrl={previewUrl}
                gradcamUrl={analysisResult.gradcam_image}
                explainedFinding={analysisResult.explained_finding || analysisResult.top_prediction.label}
                allFindings={analysisResult.predictions}
                onExplainDisease={handleExplainDisease}
                isLoadingExplain={isLoadingExplain}
                gradcamModel={analysisResult.gradcam_model}
              />
            )}
          </div>
        )}
      </main>

      <HistoryDrawer
        isOpen={historyOpen}
        onClose={() => setHistoryOpen(false)}
        history={history}
        onSelectHistoryItem={handleSelectHistoryItem}
        onClearHistory={handleClearHistory}
      />

      <footer className="border-t border-slate-800/80 py-6 text-center text-xs text-slate-500">
        <p>MediScan AI • Academic Engineering Research Project • NIH ChestX-ray14 Taxonomy</p>
      </footer>
    </div>
  );
}
