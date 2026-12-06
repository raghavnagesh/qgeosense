export function Architecture() {
  const box = "fill-white stroke-slate-300";
  return (
    <svg viewBox="0 0 860 300" className="h-auto w-full" role="img" aria-label="HQST architecture">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill="#64748b" />
        </marker>
      </defs>
      {/* temporal stream */}
      <rect x="10" y="30" width="150" height="62" rx="10" className={box} />
      <text x="85" y="56" textAnchor="middle" className="fill-slate-800 text-[13px] font-semibold">14-day window</text>
      <text x="85" y="76" textAnchor="middle" className="fill-slate-500 text-[11px]">rain · soil · flow · …</text>
      <line x1="160" y1="61" x2="205" y2="61" stroke="#64748b" strokeWidth="1.5" markerEnd="url(#arr)" />
      <rect x="205" y="30" width="130" height="62" rx="10" fill="#ecfdf5" stroke="#10b981" />
      <text x="270" y="56" textAnchor="middle" className="fill-emerald-800 text-[13px] font-semibold">GRU encoder</text>
      <text x="270" y="76" textAnchor="middle" className="fill-emerald-700 text-[11px]">temporal embedding (64)</text>

      {/* spatial stream */}
      <rect x="10" y="150" width="150" height="62" rx="10" className={box} />
      <text x="85" y="176" textAnchor="middle" className="fill-slate-800 text-[13px] font-semibold">Grid graph</text>
      <text x="85" y="196" textAnchor="middle" className="fill-slate-500 text-[11px]">static features · 4-neighbours</text>
      <line x1="160" y1="181" x2="205" y2="181" stroke="#64748b" strokeWidth="1.5" markerEnd="url(#arr)" />
      <rect x="205" y="150" width="130" height="62" rx="10" fill="#f5f3ff" stroke="#8b5cf6" />
      <text x="270" y="176" textAnchor="middle" className="fill-violet-800 text-[13px] font-semibold">2 × GCN</text>
      <text x="270" y="196" textAnchor="middle" className="fill-violet-700 text-[11px]">spatial embedding (64)</text>

      {/* fusion */}
      <line x1="335" y1="61" x2="395" y2="115" stroke="#64748b" strokeWidth="1.5" markerEnd="url(#arr)" />
      <line x1="335" y1="181" x2="395" y2="127" stroke="#64748b" strokeWidth="1.5" markerEnd="url(#arr)" />
      <rect x="395" y="90" width="110" height="62" rx="10" fill="#ecfeff" stroke="#06b6d4" />
      <text x="450" y="116" textAnchor="middle" className="fill-cyan-900 text-[13px] font-semibold">Fusion</text>
      <text x="450" y="136" textAnchor="middle" className="fill-cyan-800 text-[11px]">concat (128)</text>

      {/* heads */}
      <line x1="505" y1="108" x2="560" y2="66" stroke="#64748b" strokeWidth="1.5" markerEnd="url(#arr)" />
      <line x1="505" y1="134" x2="560" y2="176" stroke="#64748b" strokeWidth="1.5" markerEnd="url(#arr)" />
      <rect x="560" y="30" width="170" height="62" rx="10" className={box} />
      <text x="645" y="56" textAnchor="middle" className="fill-slate-800 text-[13px] font-semibold">Classical MLP head</text>
      <text x="645" y="76" textAnchor="middle" className="fill-slate-500 text-[11px]">HQST</text>
      <rect x="560" y="150" width="170" height="62" rx="10" fill="#fff1f2" stroke="#e11d48" />
      <text x="645" y="176" textAnchor="middle" className="fill-rose-800 text-[13px] font-semibold">4-qubit variational head</text>
      <text x="645" y="196" textAnchor="middle" className="fill-rose-700 text-[11px]">HQST-Quantum (PennyLane)</text>

      <line x1="730" y1="61" x2="780" y2="115" stroke="#64748b" strokeWidth="1.5" markerEnd="url(#arr)" />
      <line x1="730" y1="181" x2="780" y2="127" stroke="#64748b" strokeWidth="1.5" markerEnd="url(#arr)" />
      <circle cx="815" cy="121" r="38" fill="#0f172a" />
      <text x="815" y="117" textAnchor="middle" className="fill-white text-[12px] font-semibold">flood</text>
      <text x="815" y="133" textAnchor="middle" className="fill-slate-300 text-[11px]">prob.</text>

      <text x="10" y="260" className="fill-slate-500 text-[11px]">Same data, split, features and threshold-selection protocol for every model → any quantum effect is isolated to the head.</text>
    </svg>
  );
}
