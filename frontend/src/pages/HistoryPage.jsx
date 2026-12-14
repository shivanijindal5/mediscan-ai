import React, { useEffect, useState, useCallback } from 'react';
import { Link } from 'react-router-dom';
import { FileText, Filter, Calendar, Activity, AlertTriangle, ArrowRight, Loader2, Upload, Download } from 'lucide-react';
import Navbar from '../components/Navbar';
import AuthImage from '../components/AuthImage';
import { apiFetch, downloadScanReport } from '../api/client';

const FINDINGS_OPTIONS = [
  'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass',
  'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema',
  'Emphysema', 'Fibrosis', 'Pleural Thickening', 'Hernia'
];

export default function HistoryPage() {
  const [scans, setScans] = useState([]);
  const [total, setTotal] = useState(0);
  const [stats, setStats] = useState(null);
  const [findingFilter, setFindingFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const limit = 12;

  const fetchStats = useCallback(async () => {
    try {
      const resp = await apiFetch('/api/scans/stats');
      if (resp.ok) {
        setStats(await resp.json());
      }
    } catch {
      // non-fatal
    }
  }, []);

  const fetchScans = useCallback(async (offset = 0, append = false) => {
    if (append) setLoadingMore(true);
    else setLoading(true);

    try {
      const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
      if (findingFilter) params.set('finding', findingFilter);
      const resp = await apiFetch(`/api/scans?${params.toString()}`);
      if (resp.ok) {
        const data = await resp.json();
        setScans((prev) => (append ? [...prev, ...data.items] : data.items));
        setTotal(data.total);
      }
    } finally {
      setLoading(false);
      setLoadingMore(false);
    }
  }, [findingFilter]);

  useEffect(() => {
    fetchStats();
  }, [fetchStats]);

  useEffect(() => {
    fetchScans(0, false);
  }, [fetchScans]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Navbar isOnline={true} showHistoryButton={false} />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold text-white flex items-center gap-2">
              <FileText className="w-6 h-6 text-cyan-400" />
              My Reports
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Saved chest X-ray analyses stored privately for your account.
            </p>
          </div>

          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 bg-slate-900 border border-slate-800 rounded-xl px-3 py-2 text-xs">
              <Filter className="w-3.5 h-3.5 text-cyan-400" />
              <select
                value={findingFilter}
                onChange={(e) => setFindingFilter(e.target.value)}
                className="bg-transparent text-slate-200 focus:outline-none cursor-pointer"
              >
                <option value="" className="bg-slate-900">All Findings</option>
                {FINDINGS_OPTIONS.map((f) => (
                  <option key={f} value={f} className="bg-slate-900">{f}</option>
                ))}
              </select>
            </div>

            <Link
              to="/dashboard"
              className="px-3.5 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-bold transition flex items-center gap-1.5"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>New Scan</span>
            </Link>
          </div>
        </div>

        {/* Stats Strip */}
        {stats && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">Total Scans</div>
              <div className="text-2xl font-bold text-white mt-1 font-mono">{stats.total_scans}</div>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">Last 7 Days</div>
              <div className="text-2xl font-bold text-cyan-400 mt-1 font-mono">{stats.scans_last_7_days}</div>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">Most Common Finding</div>
              <div className="text-lg font-bold text-slate-200 mt-1 truncate">
                {stats.most_common_finding || 'None above threshold'}
              </div>
            </div>
          </div>
        )}

        {/* Scan List */}
        {loading ? (
          <div className="flex items-center justify-center py-16 text-slate-400 text-sm gap-2">
            <Loader2 className="w-5 h-5 text-cyan-400 animate-spin" />
            <span>Loading your reports...</span>
          </div>
        ) : scans.length === 0 ? (
          <div className="p-12 rounded-2xl bg-slate-900/50 border border-slate-800 text-center space-y-4">
            <Activity className="w-10 h-10 text-slate-600 mx-auto" />
            <div className="space-y-1">
              <h2 className="text-base font-semibold text-white">No saved reports yet</h2>
              <p className="text-xs text-slate-400">
                {findingFilter
                  ? `No scans matched "${findingFilter}".`
                  : 'Analyze a chest radiograph to save your first report.'}
              </p>
            </div>
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-bold transition"
            >
              <Upload className="w-4 h-4" />
              <span>Analyze First Scan</span>
            </Link>
          </div>
        ) : (
          <>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {scans.map((scan) => (
                <Link
                  key={scan.id}
                  to={`/history/${scan.id}`}
                  className="p-4 rounded-2xl bg-slate-900/70 hover:bg-slate-900 border border-slate-800 hover:border-cyan-500/40 transition flex gap-4 group"
                >
                  <AuthImage
                    src={`/api/scans/${scan.id}/image`}
                    alt={scan.original_filename}
                    className="w-20 h-20 rounded-xl object-cover bg-slate-950 border border-slate-800 shrink-0"
                  />
                  <div className="flex-1 min-w-0 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-white truncate">
                          {scan.original_filename}
                        </span>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <button
                            type="button"
                            title="Download PDF Report"
                            onClick={(e) => {
                              e.preventDefault();
                              e.stopPropagation();
                              downloadScanReport(scan.id).catch(() => {});
                            }}
                            className="p-1 rounded-md bg-slate-800 hover:bg-cyan-500/20 text-slate-400 hover:text-cyan-300 border border-slate-700 transition cursor-pointer"
                          >
                            <Download className="w-3.5 h-3.5" />
                          </button>
                          <ArrowRight className="w-4 h-4 text-slate-600 group-hover:text-cyan-400" />
                        </div>
                      </div>
                      <div className="flex items-center gap-1 text-[11px] text-slate-500 mt-1">
                        <Calendar className="w-3 h-3" />
                        <span>{new Date(scan.created_at).toLocaleString()}</span>
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-1.5 mt-2">
                      {scan.top_findings && scan.top_findings.length > 0 ? (
                        scan.top_findings.slice(0, 2).map((f) => (
                          <span
                            key={f.raw_label}
                            className="px-2 py-0.5 rounded-full bg-cyan-500/10 border border-cyan-500/20 text-cyan-300 text-[10px] font-semibold"
                          >
                            {f.label} ({f.percentage}%)
                          </span>
                        ))
                      ) : (
                        <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 text-[10px] font-semibold">
                          No findings above threshold
                        </span>
                      )}
                      {scan.is_low_confidence && (
                        <span className="px-2 py-0.5 rounded-full bg-amber-500/10 border border-amber-500/20 text-amber-300 text-[10px] font-semibold flex items-center gap-1">
                          <AlertTriangle className="w-2.5 h-2.5" /> Low confidence
                        </span>
                      )}
                    </div>
                  </div>
                </Link>
              ))}
            </div>

            {scans.length < total && (
              <div className="text-center pt-2">
                <button
                  onClick={() => fetchScans(scans.length, true)}
                  disabled={loadingMore}
                  className="px-5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-200 transition cursor-pointer"
                >
                  {loadingMore ? 'Loading...' : `Load More (${scans.length} of ${total})`}
                </button>
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}
