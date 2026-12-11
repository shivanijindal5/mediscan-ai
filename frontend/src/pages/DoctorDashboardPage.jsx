import React, { useEffect, useState, useCallback } from 'react';
import { Link } from 'react-router-dom';
import { Stethoscope, Calendar, ArrowRight, CheckCircle, Clock, Loader2, User } from 'lucide-react';
import Navbar from '../components/Navbar';
import AuthImage from '../components/AuthImage';
import { apiFetch } from '../api/client';

export default function DoctorDashboardPage() {
  const [stats, setStats] = useState(null);
  const [scans, setScans] = useState([]);
  const [total, setTotal] = useState(0);
  const [filter, setFilter] = useState('all'); // all | pending | reviewed
  const [loading, setLoading] = useState(true);
  const limit = 20;

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const statsResp = await apiFetch('/api/doctor/stats');
      if (statsResp.ok) setStats(await statsResp.json());

      const params = new URLSearchParams({ limit: String(limit), offset: '0' });
      if (filter === 'pending') params.set('reviewed', 'false');
      if (filter === 'reviewed') params.set('reviewed', 'true');
      const listResp = await apiFetch(`/api/doctor/shared-scans?${params.toString()}`);
      if (listResp.ok) {
        const data = await listResp.json();
        setScans(data.items || []);
        setTotal(data.total || 0);
      }
    } finally {
      setLoading(false);
    }
  }, [filter]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Navbar isOnline={true} showHistoryButton={false} />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold text-white flex items-center gap-2">
              <Stethoscope className="w-6 h-6 text-cyan-400" />
              Shared With Me (Doctor Dashboard)
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Review chest radiographs explicitly shared with you by patients.
            </p>
          </div>

          <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-800 rounded-xl p-1 text-xs">
            {[
              { id: 'all', label: 'All' },
              { id: 'pending', label: 'Pending' },
              { id: 'reviewed', label: 'Reviewed' },
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setFilter(tab.id)}
                className={`px-3 py-1.5 rounded-lg font-medium transition cursor-pointer ${
                  filter === tab.id
                    ? 'bg-cyan-500 text-slate-950 font-bold'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {stats && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">Total Shared</div>
              <div className="text-2xl font-bold text-white mt-1 font-mono">{stats.total_shared}</div>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">Pending Review</div>
              <div className="text-2xl font-bold text-amber-400 mt-1 font-mono">{stats.pending_count}</div>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">Reviewed</div>
              <div className="text-2xl font-bold text-emerald-400 mt-1 font-mono">{stats.reviewed_count}</div>
            </div>
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center py-16 text-slate-400 text-sm gap-2">
            <Loader2 className="w-5 h-5 text-cyan-400 animate-spin" />
            <span>Loading shared scans...</span>
          </div>
        ) : scans.length === 0 ? (
          <div className="p-12 rounded-2xl bg-slate-900/50 border border-slate-800 text-center space-y-2">
            <Stethoscope className="w-10 h-10 text-slate-600 mx-auto" />
            <h2 className="text-base font-semibold text-white">No shared scans</h2>
            <p className="text-xs text-slate-400">
              {filter === 'all'
                ? 'No patients have active shares with your account yet.'
                : `No ${filter} scans found.`}
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {scans.map((scan) => (
              <Link
                key={scan.scan_id}
                to={`/doctor/scans/${scan.scan_id}`}
                className="p-4 rounded-2xl bg-slate-900/70 hover:bg-slate-900 border border-slate-800 hover:border-cyan-500/40 transition flex gap-4 group"
              >
                <AuthImage
                  src={`/api/doctor/shared-scans/${scan.scan_id}/image`}
                  alt={`Scan #${scan.scan_id}`}
                  className="w-20 h-20 rounded-xl object-cover bg-slate-950 border border-slate-800 shrink-0"
                />
                <div className="flex-1 min-w-0 flex flex-col justify-between">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-white flex items-center gap-1 truncate">
                        <User className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                        {scan.patient_name}
                      </span>
                      <ArrowRight className="w-4 h-4 text-slate-600 group-hover:text-cyan-400 shrink-0" />
                    </div>
                    <div className="flex items-center gap-1 text-[11px] text-slate-500 mt-1">
                      <Calendar className="w-3 h-3" />
                      <span>{new Date(scan.created_at).toLocaleDateString()}</span>
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-1.5 mt-2">
                    {scan.reviewed_by_me ? (
                      <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 text-[10px] font-semibold flex items-center gap-1">
                        <CheckCircle className="w-2.5 h-2.5" /> Reviewed
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded-full bg-amber-500/10 border border-amber-500/20 text-amber-300 text-[10px] font-semibold flex items-center gap-1">
                        <Clock className="w-2.5 h-2.5" /> Pending
                      </span>
                    )}
                    {scan.top_findings && scan.top_findings.length > 0 && (
                      <span className="px-2 py-0.5 rounded-full bg-cyan-500/10 border border-cyan-500/20 text-cyan-300 text-[10px] font-semibold">
                        {scan.top_findings[0].label} ({scan.top_findings[0].percentage}%)
                      </span>
                    )}
                  </div>
                </div>
              </Link>
            ))}
          </div>
        )}
        {total > scans.length && (
          <p className="text-center text-xs text-slate-500">Showing {scans.length} of {total} shared scans.</p>
        )}
      </main>
    </div>
  );
}
