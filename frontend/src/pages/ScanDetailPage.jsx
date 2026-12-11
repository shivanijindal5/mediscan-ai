import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, Save, Trash2, Loader2, CheckCircle, AlertCircle, Download } from 'lucide-react';
import Navbar from '../components/Navbar';
import ResultsView from '../components/ResultsView';
import GradCamViewer from '../components/GradCamViewer';
import { apiFetch, downloadScanReport } from '../api/client';

export default function ScanDetailPage() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [scan, setScan] = useState(null);
  const [origUrl, setOrigUrl] = useState(null);
  const [gradcamUrl, setGradcamUrl] = useState(null);
  const [notes, setNotes] = useState('');
  const [savingNotes, setSavingNotes] = useState(false);
  const [saveMsg, setSaveMsg] = useState('');
  const [showDeleteModal, setShowDeleteModal] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [pdfError, setPdfError] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    let url1 = null;
    let url2 = null;

    (async () => {
      setLoading(true);
      setError('');
      try {
        const resp = await apiFetch(`/api/scans/${id}`);
        if (!resp.ok) {
          throw new Error(resp.status === 404 ? 'Scan not found.' : 'Failed to load scan.');
        }
        const data = await resp.json();
        if (!active) return;
        setScan(data);
        setNotes(data.notes || '');

        const imgResp = await apiFetch(`/api/scans/${id}/image`);
        if (imgResp.ok && active) {
          url1 = URL.createObjectURL(await imgResp.blob());
          setOrigUrl(url1);
        }
        if (data.has_gradcam) {
          const gcResp = await apiFetch(`/api/scans/${id}/gradcam`);
          if (gcResp.ok && active) {
            url2 = URL.createObjectURL(await gcResp.blob());
            setGradcamUrl(url2);
          }
        }
      } catch (err) {
        if (active) setError(err.message || 'Failed to load scan.');
      } finally {
        if (active) setLoading(false);
      }
    })();

    return () => {
      active = false;
      if (url1) URL.revokeObjectURL(url1);
      if (url2) URL.revokeObjectURL(url2);
    };
  }, [id]);

  const handleSaveNotes = async () => {
    setSavingNotes(true);
    setSaveMsg('');
    try {
      const resp = await apiFetch(`/api/scans/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ notes }),
      });
      if (resp.ok) {
        const updated = await resp.json();
        setScan(updated);
        setSaveMsg('Notes saved.');
      }
    } finally {
      setSavingNotes(false);
    }
  };

  const handleDownloadPdf = async () => {
    setDownloadingPdf(true);
    setPdfError('');
    try {
      await downloadScanReport(id);
    } catch (err) {
      setPdfError(err.message || 'Failed to download PDF report.');
    } finally {
      setDownloadingPdf(false);
    }
  };

  const handleDelete = async () => {
    setDeleting(true);
    try {
      const resp = await apiFetch(`/api/scans/${id}`, { method: 'DELETE' });
      if (resp.ok) {
        navigate('/history', { replace: true });
      }
    } finally {
      setDeleting(false);
    }
  };

  const buildResultsViewModel = (s) => {
    const preds = s.predictions || [];
    const hasFindings = (s.top_findings || []).length > 0;
    const top = hasFindings ? s.top_findings[0] : preds[0];
    const topPrediction = hasFindings
      ? {
          label: top.label,
          raw_label: top.raw_label,
          confidence: top.confidence,
          percentage: top.percentage,
          risk_level: top.risk_level,
          is_detected: true,
        }
      : {
          label: s.is_low_confidence
            ? 'No findings (all probabilities weak / low confidence)'
            : 'No findings above threshold',
          raw_label: 'No_Finding',
          confidence: top ? top.confidence : 0,
          percentage: top ? top.percentage : 0,
          risk_level: 'Low',
          is_detected: false,
          highest_pathology: top ? `${top.label} (${top.percentage}%)` : null,
        };

    return {
      top_prediction: topPrediction,
      predictions: preds,
      inference_time_ms: 0,
      has_findings: hasFindings,
      low_confidence: s.is_low_confidence,
      input_quality: s.input_quality,
      warnings: s.is_low_confidence ? ['Low confidence: all pathology scores are weak.'] : [],
      model_info: { ensemble: s.model_version, training_data: 'Saved historical scan record' },
      threshold_type: 'saved_scan',
      per_class_thresholds_active: true,
    };
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Navbar isOnline={true} showHistoryButton={false} />

      <main className="flex-1 max-w-5xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
        <div className="flex items-center justify-between">
          <Link
            to="/history"
            className="inline-flex items-center gap-2 text-xs text-slate-400 hover:text-cyan-400 transition"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Back to My Reports</span>
          </Link>

          {scan && (
            <div className="flex items-center gap-2">
              <button
                onClick={handleDownloadPdf}
                disabled={downloadingPdf}
                className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 disabled:opacity-50 border border-cyan-500/30 text-cyan-300 text-xs font-semibold transition cursor-pointer"
              >
                {downloadingPdf ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                <span>{downloadingPdf ? 'Generating PDF...' : 'Download PDF Report'}</span>
              </button>
              <button
                onClick={() => setShowDeleteModal(true)}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 border border-rose-500/30 text-rose-300 text-xs font-medium transition cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Delete Scan</span>
              </button>
            </div>
          )}
        </div>

        {pdfError && (
          <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{pdfError}</span>
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center py-20 text-slate-400 text-sm gap-2">
            <Loader2 className="w-5 h-5 text-cyan-400 animate-spin" />
            <span>Loading scan report...</span>
          </div>
        ) : error ? (
          <div className="p-6 rounded-2xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm flex items-center gap-2">
            <AlertCircle className="w-5 h-5 shrink-0" />
            <span>{error}</span>
          </div>
        ) : scan && (
          <div className="space-y-6">
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div>
                <span className="text-slate-400">File: </span>
                <span className="text-white font-semibold">{scan.original_filename}</span>
              </div>
              <div className="text-slate-400">
                Analyzed: {new Date(scan.created_at).toLocaleString()}
              </div>
            </div>

            <ResultsView
              result={buildResultsViewModel(scan)}
              threshold={0.5}
              onThresholdChange={() => {}}
            />

            {origUrl && (
              <GradCamViewer
                originalUrl={origUrl}
                gradcamUrl={gradcamUrl}
                explainedFinding={
                  (scan.top_findings && scan.top_findings[0]?.label) ||
                  (scan.predictions && scan.predictions[0]?.label) ||
                  'Finding'
                }
                allFindings={[]}
                onExplainDisease={() => {}}
                isLoadingExplain={false}
                gradcamModel="DenseNet-121 (denseblock4)"
              />
            )}

            {/* Editable Notes */}
            <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">Notes</h3>
                {saveMsg && (
                  <span className="text-xs text-emerald-400 flex items-center gap-1">
                    <CheckCircle className="w-3.5 h-3.5" /> {saveMsg}
                  </span>
                )}
              </div>
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Add personal or study notes for this scan..."
                className="w-full p-3 rounded-xl bg-slate-950 border border-slate-800 focus:border-cyan-500 focus:outline-none text-xs text-slate-200"
              />
              <div className="flex justify-end">
                <button
                  onClick={handleSaveNotes}
                  disabled={savingNotes}
                  className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 text-xs font-bold transition cursor-pointer"
                >
                  <Save className="w-3.5 h-3.5" />
                  <span>{savingNotes ? 'Saving...' : 'Save Notes'}</span>
                </button>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* In-Page Delete Confirmation Modal */}
      {showDeleteModal && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-sm p-6 rounded-2xl bg-slate-900 border border-slate-800 shadow-2xl space-y-4">
            <h3 className="text-base font-bold text-white">Delete this scan?</h3>
            <p className="text-xs text-slate-400">
              This permanently removes the scan record, uploaded radiograph, and Grad-CAM heatmap from storage.
            </p>
            <div className="flex justify-end gap-2 pt-2">
              <button
                onClick={() => setShowDeleteModal(false)}
                disabled={deleting}
                className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 font-medium cursor-pointer"
              >
                Cancel
              </button>
              <button
                onClick={handleDelete}
                disabled={deleting}
                className="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-xs text-white font-bold cursor-pointer"
              >
                {deleting ? 'Deleting...' : 'Delete Permanently'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
