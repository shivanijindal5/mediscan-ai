import React, { useEffect, useState, useCallback } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  ArrowLeft,
  Save,
  Trash2,
  Loader2,
  CheckCircle,
  AlertCircle,
  Download,
  Share2,
  Search,
  UserCheck,
  XCircle,
  Stethoscope,
  History,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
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

  // Sharing, Reviews & Access Log state
  const [shares, setShares] = useState([]);
  const [reviews, setReviews] = useState([]);
  const [accessLogs, setAccessLogs] = useState([]);
  const [showAccessLog, setShowAccessLog] = useState(false);

  const [doctorQuery, setDoctorQuery] = useState('');
  const [doctorResults, setDoctorResults] = useState([]);
  const [searchingDoctors, setSearchingDoctors] = useState(false);
  const [sharingDoctorId, setSharingDoctorId] = useState(null);
  const [shareMsg, setShareMsg] = useState('');
  const [shareError, setShareError] = useState('');
  const [revokeTarget, setRevokeTarget] = useState(null);
  const [revoking, setRevoking] = useState(false);

  const loadSharingData = useCallback(async () => {
    try {
      const [sharesResp, reviewsResp, logResp] = await Promise.all([
        apiFetch(`/api/scans/${id}/shares`),
        apiFetch(`/api/scans/${id}/reviews`),
        apiFetch(`/api/scans/${id}/access-log`),
      ]);
      if (sharesResp.ok) {
        const sData = await sharesResp.json();
        setShares(sData.shares || []);
      }
      if (reviewsResp.ok) {
        const rData = await reviewsResp.json();
        setReviews(rData.reviews || []);
      }
      if (logResp.ok) {
        const lData = await logResp.json();
        setAccessLogs(lData.logs || []);
      }
    } catch {
      // Non-fatal
    }
  }, [id]);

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
        if (active) {
          await loadSharingData();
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
  }, [id, loadSharingData]);

  // Debounced doctor search (minimum 3 characters)
  useEffect(() => {
    const q = doctorQuery.trim();
    if (q.length < 3) {
      setDoctorResults([]);
      setSearchingDoctors(false);
      return;
    }
    let active = true;
    setSearchingDoctors(true);
    const timer = setTimeout(async () => {
      try {
        const resp = await apiFetch(`/api/doctors?query=${encodeURIComponent(q)}`);
        if (resp.ok && active) {
          const data = await resp.json();
          setDoctorResults(data.doctors || []);
        }
      } catch {
        // ignore
      } finally {
        if (active) setSearchingDoctors(false);
      }
    }, 300);

    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [doctorQuery]);

  const handleShareWithDoctor = async (doctor) => {
    setSharingDoctorId(doctor.id);
    setShareMsg('');
    setShareError('');
    try {
      const resp = await apiFetch(`/api/scans/${id}/shares`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ doctor_id: doctor.id }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || 'Failed to share scan.');
      }
      setShareMsg(`Shared with ${doctor.full_name}.`);
      setDoctorQuery('');
      setDoctorResults([]);
      await loadSharingData();
    } catch (err) {
      setShareError(err.message || 'Failed to share scan.');
    } finally {
      setSharingDoctorId(null);
    }
  };

  const handleRevokeShare = async () => {
    if (!revokeTarget) return;
    setRevoking(true);
    setShareMsg('');
    setShareError('');
    try {
      const resp = await apiFetch(`/api/scans/${id}/shares/${revokeTarget.doctor_id}`, {
        method: 'DELETE',
      });
      if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        throw new Error(data.detail || 'Failed to revoke share.');
      }
      setShareMsg(`Revoked access for ${revokeTarget.doctor_name}.`);
      setRevokeTarget(null);
      await loadSharingData();
    } catch (err) {
      setShareError(err.message || 'Failed to revoke share.');
    } finally {
      setRevoking(false);
    }
  };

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

            {/* Share with Doctor Panel */}
            <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-4">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div className="flex items-center gap-2">
                  <Share2 className="w-4 h-4 text-cyan-400" />
                  <h3 className="text-sm font-semibold text-white">Share with Doctor</h3>
                </div>
                {shareMsg && (
                  <span className="text-xs text-emerald-400 flex items-center gap-1">
                    <CheckCircle className="w-3.5 h-3.5" /> {shareMsg}
                  </span>
                )}
                {shareError && (
                  <span className="text-xs text-rose-400 flex items-center gap-1">
                    <AlertCircle className="w-3.5 h-3.5" /> {shareError}
                  </span>
                )}
              </div>

              <div className="relative">
                <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={doctorQuery}
                  onChange={(e) => setDoctorQuery(e.target.value)}
                  placeholder="Search doctor by name or exact email (min 3 characters)..."
                  className="w-full pl-9 pr-4 py-2.5 rounded-xl bg-slate-950 border border-slate-800 focus:border-cyan-500 focus:outline-none text-xs text-slate-200"
                />
                {searchingDoctors && (
                  <Loader2 className="w-4 h-4 text-cyan-400 animate-spin absolute right-3 top-1/2 -translate-y-1/2" />
                )}
              </div>

              {doctorQuery.trim().length >= 3 && !searchingDoctors && (
                <div className="rounded-xl bg-slate-950 border border-slate-800 divide-y divide-slate-800">
                  {doctorResults.length === 0 ? (
                    <div className="p-3 text-xs text-slate-500">
                      No active doctors found matching &ldquo;{doctorQuery.trim()}&rdquo;.
                    </div>
                  ) : (
                    doctorResults.map((doc) => {
                      const alreadyShared = shares.some((s) => s.doctor_id === doc.id);
                      return (
                        <div
                          key={doc.id}
                          className="p-3 flex items-center justify-between gap-3 text-xs"
                        >
                          <div>
                            <div className="font-semibold text-white">{doc.full_name}</div>
                            <div className="text-slate-400">{doc.masked_email}</div>
                          </div>
                          <button
                            onClick={() => handleShareWithDoctor(doc)}
                            disabled={alreadyShared || sharingDoctorId === doc.id}
                            className="px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 font-bold transition cursor-pointer"
                          >
                            {alreadyShared
                              ? 'Shared'
                              : sharingDoctorId === doc.id
                                ? 'Sharing...'
                                : 'Share'}
                          </button>
                        </div>
                      );
                    })
                  )}
                </div>
              )}

              <div className="space-y-2">
                <div className="text-xs font-medium text-slate-400">Active Shares</div>
                {shares.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    This scan is private and not currently shared with any doctor.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {shares.map((s) => (
                      <div
                        key={s.id}
                        className="p-3 rounded-xl bg-slate-950/70 border border-slate-800 flex items-center justify-between gap-3 text-xs"
                      >
                        <div className="flex items-center gap-2.5">
                          <UserCheck className="w-4 h-4 text-emerald-400 shrink-0" />
                          <div>
                            <div className="font-semibold text-white">{s.doctor_name}</div>
                            <div className="text-slate-400">
                              {s.masked_email} &bull; Shared {new Date(s.created_at).toLocaleDateString()}
                            </div>
                          </div>
                        </div>
                        <button
                          onClick={() => setRevokeTarget(s)}
                          className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 border border-rose-500/30 text-rose-300 font-medium transition cursor-pointer"
                        >
                          <XCircle className="w-3.5 h-3.5" />
                          <span>Revoke</span>
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Doctor Reviews Section */}
            <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-4">
              <div className="flex items-center gap-2">
                <Stethoscope className="w-4 h-4 text-cyan-400" />
                <h3 className="text-sm font-semibold text-white">Doctor Reviews</h3>
              </div>

              {reviews.length === 0 ? (
                <p className="text-xs text-slate-500">
                  No doctor reviews yet. Share this scan with a doctor to receive clinical feedback.
                </p>
              ) : (
                <div className="space-y-4">
                  {reviews.map((rev) => {
                    const badgeClass =
                      rev.overall_assessment === 'agree'
                        ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                        : rev.overall_assessment === 'partially_agree'
                          ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                          : 'bg-rose-500/15 text-rose-300 border-rose-500/30';
                    const assessmentLabel = rev.overall_assessment.replace('_', ' ');

                    return (
                      <div
                        key={rev.id}
                        className="p-4 rounded-xl bg-slate-950/70 border border-slate-800 space-y-3"
                      >
                        <div className="flex items-center justify-between flex-wrap gap-2">
                          <div>
                            <span className="text-xs font-semibold text-white">{rev.doctor_name}</span>
                            <span className="text-xs text-slate-500 ml-2">
                              Updated {new Date(rev.updated_at).toLocaleString()}
                            </span>
                          </div>
                          <span
                            className={`px-2.5 py-0.5 rounded-full border text-[11px] font-semibold capitalize ${badgeClass}`}
                          >
                            {assessmentLabel}
                          </span>
                        </div>

                        {rev.finding_reviews && rev.finding_reviews.length > 0 && (
                          <div className="flex flex-wrap gap-2">
                            {rev.finding_reviews.map((fr, idx) => {
                              const vClass =
                                fr.verdict === 'confirmed'
                                  ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                                  : fr.verdict === 'rejected'
                                    ? 'bg-rose-500/10 text-rose-300 border-rose-500/30'
                                    : 'bg-slate-800 text-slate-300 border-slate-700';
                              return (
                                <span
                                  key={`${fr.finding}-${idx}`}
                                  className={`px-2.5 py-1 rounded-lg border text-[11px] font-medium ${vClass}`}
                                >
                                  {fr.finding}: <strong className="capitalize">{fr.verdict}</strong>
                                </span>
                              );
                            })}
                          </div>
                        )}

                        {rev.comment && (
                          <p className="text-xs text-slate-300 whitespace-pre-wrap leading-relaxed">
                            {rev.comment}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Collapsible Access Log */}
            <div className="rounded-2xl bg-slate-900/60 border border-slate-800 overflow-hidden">
              <button
                type="button"
                onClick={() => setShowAccessLog((v) => !v)}
                className="w-full px-6 py-4 flex items-center justify-between text-left hover:bg-slate-900/80 transition cursor-pointer"
              >
                <div className="flex items-center gap-2">
                  <History className="w-4 h-4 text-cyan-400" />
                  <h3 className="text-sm font-semibold text-white">
                    Access Log ({accessLogs.length})
                  </h3>
                </div>
                {showAccessLog ? (
                  <ChevronUp className="w-4 h-4 text-slate-400" />
                ) : (
                  <ChevronDown className="w-4 h-4 text-slate-400" />
                )}
              </button>

              {showAccessLog && (
                <div className="px-6 pb-5 pt-1 border-t border-slate-800">
                  {accessLogs.length === 0 ? (
                    <p className="text-xs text-slate-500 py-2">No access events recorded yet.</p>
                  ) : (
                    <div className="divide-y divide-slate-800/80">
                      {accessLogs.map((entry) => (
                        <div
                          key={entry.id}
                          className="py-2.5 flex items-center justify-between gap-3 text-xs"
                        >
                          <div className="flex items-center gap-2">
                            <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-semibold uppercase text-[10px]">
                              {entry.action}
                            </span>
                            <span className="text-white font-medium">{entry.actor_name}</span>
                            <span className="text-slate-500">({entry.actor_role})</span>
                          </div>
                          <span className="text-slate-400">
                            {new Date(entry.created_at).toLocaleString()}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}
      </main>

      {/* In-Page Revoke Share Confirmation Modal */}
      {revokeTarget && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-sm p-6 rounded-2xl bg-slate-900 border border-slate-800 shadow-2xl space-y-4">
            <h3 className="text-base font-bold text-white">Revoke doctor access?</h3>
            <p className="text-xs text-slate-400">
              <span className="text-white font-semibold">{revokeTarget.doctor_name}</span> will
              immediately lose access to this scan and its images. Any review already submitted will
              remain visible to you.
            </p>
            <div className="flex justify-end gap-2 pt-2">
              <button
                onClick={() => setRevokeTarget(null)}
                disabled={revoking}
                className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 font-medium cursor-pointer"
              >
                Cancel
              </button>
              <button
                onClick={handleRevokeShare}
                disabled={revoking}
                className="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-xs text-white font-bold cursor-pointer"
              >
                {revoking ? 'Revoking...' : 'Revoke Access'}
              </button>
            </div>
          </div>
        </div>
      )}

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
