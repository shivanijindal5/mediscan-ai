import React, { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, Save, Loader2, CheckCircle, AlertCircle, Stethoscope } from 'lucide-react';
import Navbar from '../components/Navbar';
import ResultsView from '../components/ResultsView';
import GradCamViewer from '../components/GradCamViewer';
import { apiFetch } from '../api/client';

export default function DoctorReviewPage() {
  const { id } = useParams();
  const [scan, setScan] = useState(null);
  const [origUrl, setOrigUrl] = useState(null);
  const [gradcamUrl, setGradcamUrl] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [assessment, setAssessment] = useState('agree');
  const [comment, setComment] = useState('');
  const [findingVerdicts, setFindingVerdicts] = useState({});
  const [saving, setSaving] = useState(false);
  const [saveMsg, setSaveMsg] = useState('');
  const [saveErr, setSaveErr] = useState('');

  useEffect(() => {
    let active = true;
    let url1 = null;
    let url2 = null;

    (async () => {
      setLoading(true);
      setError('');
      try {
        const resp = await apiFetch(`/api/doctor/shared-scans/${id}`);
        if (!resp.ok) {
          throw new Error(resp.status === 404 ? 'Shared scan not found or access revoked.' : 'Failed to load shared scan.');
        }
        const data = await resp.json();
        if (!active) return;
        setScan(data);

        // Initialize review form from existing review or top findings
        const initialVerdicts = {};
        const targets = (data.top_findings && data.top_findings.length > 0)
          ? data.top_findings
          : (data.predictions || []).slice(0, 1);
        for (const f of targets) {
          initialVerdicts[f.label] = 'uncertain';
        }
        if (data.my_review) {
          setAssessment(data.my_review.overall_assessment || 'agree');
          setComment(data.my_review.comment || '');
          for (const fr of (data.my_review.finding_reviews || [])) {
            initialVerdicts[fr.finding] = fr.verdict;
          }
        }
        setFindingVerdicts(initialVerdicts);

        const imgResp = await apiFetch(`/api/doctor/shared-scans/${id}/image`);
        if (imgResp.ok && active) {
          url1 = URL.createObjectURL(await imgResp.blob());
          setOrigUrl(url1);
        }
        if (data.has_gradcam) {
          const gcResp = await apiFetch(`/api/doctor/shared-scans/${id}/gradcam`);
          if (gcResp.ok && active) {
            url2 = URL.createObjectURL(await gcResp.blob());
            setGradcamUrl(url2);
          }
        }
      } catch (err) {
        if (active) setError(err.message || 'Failed to load shared scan.');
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

  const handleSaveReview = async (e) => {
    e.preventDefault();
    setSaving(true);
    setSaveMsg('');
    setSaveErr('');
    try {
      const finding_reviews = Object.entries(findingVerdicts).map(([finding, verdict]) => ({
        finding,
        verdict,
      }));
      const resp = await apiFetch(`/api/doctor/shared-scans/${id}/review`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          overall_assessment: assessment,
          comment: comment || null,
          finding_reviews,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || 'Failed to save review.');
      }
      setSaveMsg('Review saved.');
    } catch (err) {
      setSaveErr(err.message || 'Failed to save review.');
    } finally {
      setSaving(false);
    }
  };

  const buildResultsViewModel = (s) => {
    const preds = s.predictions || [];
    const hasFindings = (s.top_findings || []).length > 0;
    const top = hasFindings ? s.top_findings[0] : preds[0];
    return {
      top_prediction: hasFindings
        ? { ...top, is_detected: true }
        : {
            label: s.is_low_confidence ? 'No findings (all probabilities weak / low confidence)' : 'No findings above threshold',
            raw_label: 'No_Finding',
            confidence: top ? top.confidence : 0,
            percentage: top ? top.percentage : 0,
            risk_level: 'Low',
            is_detected: false,
            highest_pathology: top ? `${top.label} (${top.percentage}%)` : null,
          },
      predictions: preds,
      inference_time_ms: 0,
      has_findings: hasFindings,
      low_confidence: s.is_low_confidence,
      input_quality: s.input_quality,
      warnings: s.is_low_confidence ? ['Low confidence: all pathology scores are weak.'] : [],
      model_info: { ensemble: s.model_version, training_data: 'Shared patient scan (read-only)' },
      threshold_type: 'saved_scan',
      per_class_thresholds_active: true,
    };
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Navbar isOnline={true} showHistoryButton={false} />

      <main className="flex-1 max-w-5xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
        <Link
          to="/doctor"
          className="inline-flex items-center gap-2 text-xs text-slate-400 hover:text-cyan-400 transition"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Doctor Dashboard</span>
        </Link>

        {loading ? (
          <div className="flex items-center justify-center py-20 text-slate-400 text-sm gap-2">
            <Loader2 className="w-5 h-5 text-cyan-400 animate-spin" />
            <span>Loading shared scan...</span>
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
                <span className="text-slate-400">Patient: </span>
                <span className="text-white font-semibold">{scan.patient_name}</span>
                <span className="text-slate-500 ml-3">({scan.original_filename})</span>
              </div>
              <div className="text-slate-400">
                Scan Date: {new Date(scan.created_at).toLocaleString()}
              </div>
            </div>

            {/* Doctor Review Form */}
            <form onSubmit={handleSaveReview} className="p-6 rounded-2xl bg-slate-900/80 border border-cyan-500/30 space-y-5">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-bold text-white flex items-center gap-2">
                  <Stethoscope className="w-5 h-5 text-cyan-400" />
                  Doctor Review
                </h2>
                {saveMsg && (
                  <span className="text-xs text-emerald-400 flex items-center gap-1">
                    <CheckCircle className="w-4 h-4" /> {saveMsg}
                  </span>
                )}
              </div>

              {saveErr && (
                <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs">
                  {saveErr}
                </div>
              )}

              {Object.keys(findingVerdicts).length > 0 && (
                <div className="space-y-2">
                  <label className="block text-xs font-semibold text-slate-300">Per-Finding Verdicts</label>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {Object.entries(findingVerdicts).map(([finding, verdict]) => (
                      <div key={finding} className="p-3 rounded-xl bg-slate-950 border border-slate-800 flex items-center justify-between gap-2">
                        <span className="text-xs font-medium text-slate-200">{finding}</span>
                        <select
                          value={verdict}
                          onChange={(e) => setFindingVerdicts((prev) => ({ ...prev, [finding]: e.target.value }))}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2 py-1 text-xs text-cyan-300 focus:outline-none"
                        >
                          <option value="confirmed">Confirmed</option>
                          <option value="rejected">Rejected</option>
                          <option value="uncertain">Uncertain</option>
                        </select>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-semibold text-slate-300 mb-1.5">Overall Assessment</label>
                  <select
                    value={assessment}
                    onChange={(e) => setAssessment(e.target.value)}
                    className="w-full p-2.5 rounded-xl bg-slate-950 border border-slate-800 text-xs text-white focus:border-cyan-500 focus:outline-none"
                  >
                    <option value="agree">Agree with AI output</option>
                    <option value="partially_agree">Partially agree</option>
                    <option value="disagree">Disagree with AI output</option>
                  </select>
                </div>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1.5">
                  <label className="font-semibold text-slate-300">Review Comment</label>
                  <span className="text-slate-500 font-mono">{comment.length} / 2000</span>
                </div>
                <textarea
                  rows={3}
                  maxLength={2000}
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                  placeholder="Enter your review notes for the patient..."
                  className="w-full p-3 rounded-xl bg-slate-950 border border-slate-800 focus:border-cyan-500 focus:outline-none text-xs text-slate-200"
                />
              </div>

              <div className="flex justify-end">
                <button
                  type="submit"
                  disabled={saving}
                  className="flex items-center gap-1.5 px-5 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 text-xs font-bold transition cursor-pointer"
                >
                  <Save className="w-4 h-4" />
                  <span>{saving ? 'Saving...' : 'Save Review'}</span>
                </button>
              </div>
            </form>

            <ResultsView
              result={buildResultsViewModel(scan)}
              threshold={0.5}
              onThresholdChange={() => {}}
            />

            {origUrl && (
              <GradCamViewer
                originalUrl={origUrl}
                gradcamUrl={gradcamUrl}
                explainedFinding={(scan.top_findings && scan.top_findings[0]?.label) || 'Finding'}
                allFindings={[]}
                onExplainDisease={() => {}}
                isLoadingExplain={false}
                gradcamModel="DenseNet-121 (denseblock4)"
              />
            )}
          </div>
        )}
      </main>
    </div>
  );
}
