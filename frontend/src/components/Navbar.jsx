import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Activity, History, Cpu, LogOut, User, FileText, Stethoscope, Shield } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { apiFetch } from '../api/client';

export default function Navbar({ onToggleHistory, historyCount = 0, isOnline, showHistoryButton = true }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [pendingCount, setPendingCount] = useState(0);

  useEffect(() => {
    if (!user || user.role !== 'doctor') {
      setPendingCount(0);
      return;
    }
    let active = true;
    (async () => {
      try {
        const resp = await apiFetch('/api/doctor/stats');
        if (resp.ok && active) {
          const data = await resp.json();
          setPendingCount(data.pending_count || 0);
        }
      } catch {
        // ignore
      }
    })();
    return () => {
      active = false;
    };
  }, [user]);

  const handleLogout = async () => {
    await logout();
    navigate('/login', { replace: true });
  };

  return (
    <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur-md sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <Link to="/dashboard" className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-600 to-blue-500 flex items-center justify-center shadow-lg shadow-cyan-500/20">
            <Activity className="w-5 h-5 text-white" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-xl font-bold tracking-tight text-white">MediScan</span>
              <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">AI</span>
            </div>
            <p className="text-xs text-slate-400">Multi-Disease Medical Imaging Analysis</p>
          </div>
        </Link>

        <div className="flex items-center space-x-3">
          <div className="hidden md:flex items-center space-x-2 px-3 py-1.5 rounded-full bg-slate-800/80 border border-slate-700 text-xs">
            <div className={`w-2 h-2 rounded-full ${isOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-500'}`}></div>
            <span className="text-slate-300 flex items-center gap-1">
              <Cpu className="w-3.5 h-3.5 text-slate-400" />
              {isOnline ? 'Research Engine Ready (DenseNet-121 + ResNet-50)' : 'Backend Offline'}
            </span>
          </div>

          {user ? (
            <>
              <Link
                to="/history"
                className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 hover:text-white transition text-xs font-medium"
              >
                <FileText className="w-3.5 h-3.5 text-cyan-400" />
                <span>My Reports</span>
              </Link>

              {user.role === 'doctor' && (
                <Link
                  to="/doctor"
                  className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 border border-cyan-500/30 text-cyan-300 transition text-xs font-medium"
                >
                  <Stethoscope className="w-3.5 h-3.5" />
                  <span>Doctor Dashboard</span>
                  {pendingCount > 0 && (
                    <span className="bg-amber-400 text-slate-950 px-1.5 py-0.2 rounded-full text-[10px] font-bold">
                      {pendingCount}
                    </span>
                  )}
                </Link>
              )}

              {user.role === 'admin' && (
                <Link
                  to="/admin/users"
                  className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 hover:text-white transition text-xs font-medium"
                >
                  <Shield className="w-3.5 h-3.5 text-cyan-400" />
                  <span>Admin Users</span>
                </Link>
              )}

              <div className="hidden sm:flex items-center space-x-2 px-3 py-1.5 rounded-lg bg-slate-800/60 border border-slate-700 text-xs">
                <User className="w-3.5 h-3.5 text-cyan-400" />
                <span className="text-slate-200 font-medium">{user.full_name}</span>
                {user.role !== 'patient' && (
                  <span className="px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 uppercase text-[10px] font-bold">
                    {user.role}
                  </span>
                )}
              </div>

              {showHistoryButton && onToggleHistory && (
                <button
                  onClick={onToggleHistory}
                  className="flex items-center space-x-2 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 hover:text-white transition text-xs font-medium cursor-pointer"
                  title="View Scan History"
                >
                  <History className="w-4 h-4 text-cyan-400" />
                  <span className="hidden sm:inline">History</span>
                  {historyCount > 0 && (
                    <span className="bg-cyan-500 text-slate-950 px-1.5 py-0.2 rounded-full text-[10px] font-bold">
                      {historyCount}
                    </span>
                  )}
                </button>
              )}

              <button
                onClick={handleLogout}
                className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-rose-500/20 border border-slate-700 hover:border-rose-500/40 text-slate-200 hover:text-rose-300 transition text-xs font-medium cursor-pointer"
                title="Sign out"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span>Logout</span>
              </button>
            </>
          ) : (
            <div className="flex items-center space-x-2">
              <Link
                to="/login"
                className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 text-xs font-medium transition"
              >
                Login
              </Link>
              <Link
                to="/register"
                className="px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-bold transition"
              >
                Register
              </Link>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
