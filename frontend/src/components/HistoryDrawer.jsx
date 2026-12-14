import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { History, X, Clock, ArrowRight, Activity, Loader2 } from 'lucide-react';
import { apiFetch } from '../api/client';

export default function HistoryDrawer({ isOpen, onClose, refreshTrigger = 0 }) {
  const [scans, setScans] = useState([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!isOpen) return;
    let active = true;
    setLoading(true);
    (async () => {
      try {
        const resp = await apiFetch('/api/scans?limit=10&offset=0');
        if (resp.ok && active) {
          const data = await resp.json();
          setScans(data.items || []);
        }
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [isOpen, refreshTrigger]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 overflow-hidden bg-slate-950/70 backdrop-blur-sm flex justify-end transition-opacity">
      <div className="w-full max-w-md bg-slate-900 border-l border-slate-800 h-full p-6 shadow-2xl flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between pb-4 border-b border-slate-800">
            <div className="flex items-center space-x-2">
              <History className="w-5 h-5 text-cyan-400" />
              <h3 className="text-base font-bold text-white">Recent Scans</h3>
            </div>
            <button
              onClick={onClose}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-white transition cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <p className="text-xs text-slate-400 my-3">
            Latest saved analyses from your account.
          </p>

          <div className="space-y-3 mt-4 max-h-[70vh] overflow-y-auto pr-1">
            {loading ? (
              <div className="flex items-center justify-center py-12 text-slate-400 text-xs gap-2">
                <Loader2 className="w-4 h-4 text-cyan-400 animate-spin" />
                <span>Loading...</span>
              </div>
            ) : scans.length === 0 ? (
              <div className="text-center py-12 text-slate-500 text-xs">
                No past scans recorded yet. Upload and analyze an X-ray to build history.
              </div>
            ) : (
              scans.map((item) => {
                const top = item.top_findings && item.top_findings[0];
                return (
                  <Link
                    key={item.id}
                    to={`/history/${item.id}`}
                    onClick={onClose}
                    className="block p-3.5 rounded-xl bg-slate-950/80 hover:bg-slate-950 border border-slate-800 hover:border-cyan-500/40 transition group"
                  >
                    <div className="flex items-start justify-between">
                      <div>
                        <div className="flex items-center space-x-1.5">
                          <Activity className="w-3.5 h-3.5 text-cyan-400" />
                          <span className="text-xs font-semibold text-white">
                            {top ? top.label : 'No findings above threshold'}
                          </span>
                        </div>
                        <span className="text-[11px] text-cyan-400 font-mono">
                          {top ? `${top.percentage}% Confidence` : item.is_low_confidence ? 'Low confidence' : 'Below cutoff'}
                        </span>
                      </div>

                      <ArrowRight className="w-4 h-4 text-slate-600 group-hover:text-cyan-400 transition transform group-hover:translate-x-0.5" />
                    </div>

                    <div className="mt-2 flex items-center justify-between text-[10px] text-slate-500">
                      <span className="truncate max-w-[180px]">{item.original_filename}</span>
                      <span className="flex items-center gap-1">
                        <Clock className="w-3 h-3" />
                        {new Date(item.created_at).toLocaleDateString()}
                      </span>
                    </div>
                  </Link>
                );
              })
            )}
          </div>
        </div>

        <div className="pt-4 border-t border-slate-800">
          <Link
            to="/history"
            onClick={onClose}
            className="w-full flex items-center justify-center space-x-2 py-2.5 rounded-xl bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-300 border border-cyan-500/20 text-xs font-medium transition"
          >
            <span>Open My Reports</span>
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </div>
    </div>
  );
}
