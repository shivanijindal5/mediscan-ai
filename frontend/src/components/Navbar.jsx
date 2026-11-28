import React from 'react';
import { Activity, History, ShieldAlert, Cpu } from 'lucide-react';

export default function Navbar({ onToggleHistory, historyCount, isOnline }) {
  return (
    <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur-md sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center space-x-3">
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
        </div>

        <div className="flex items-center space-x-4">
          <div className="hidden sm:flex items-center space-x-2 px-3 py-1.5 rounded-full bg-slate-800/80 border border-slate-700 text-xs">
            <div className={`w-2 h-2 rounded-full ${isOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-500'}`}></div>
            <span className="text-slate-300 flex items-center gap-1">
              <Cpu className="w-3.5 h-3.5 text-slate-400" />
              {isOnline ? 'Research Engine Ready (DenseNet-121 + ResNet-50)' : 'Backend Offline'}
            </span>
          </div>

          <button
            onClick={onToggleHistory}
            className="flex items-center space-x-2 px-3.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 hover:text-white transition text-xs font-medium cursor-pointer"
            title="View Scan History"
          >
            <History className="w-4 h-4 text-cyan-400" />
            <span>History</span>
            {historyCount > 0 && (
              <span className="bg-cyan-500 text-slate-950 px-1.5 py-0.2 rounded-full text-[10px] font-bold">
                {historyCount}
              </span>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
