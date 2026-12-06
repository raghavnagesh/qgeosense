"use client";
import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useDS } from "@/components/DataSource";
import { Badge, Card, CardHeader, Code, Empty, Loading, PageTitle } from "@/components/ui";
import { MODEL_COLORS, fmt } from "@/lib/colors";
import type { ModelEntry } from "@/lib/types";

type Tab = "roc" | "pr" | "cal";

/** confusion matrix at an arbitrary threshold, reconstructed from the saved ROC curve */
function atThreshold(m: ModelEntry, t: number) {
  const { fpr, tpr, thresholds } = m.roc;
  const P = m.test.positive_count ?? 0, N = m.test.negative_count ?? 0;
  let idx = 0;
  for (let i = 0; i < thresholds.length; i++) {
    const th = thresholds[i] == null ? Infinity : (thresholds[i] as number);
    if (th >= t) idx = i; else break;
  }
  const tp = tpr[idx] * P, fp = fpr[idx] * N;
  const fn = P - tp, tn = N - fp;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = P > 0 ? tp / P : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return { tp, fp, fn, tn, precision, recall, f1, fpr: N > 0 ? fp / N : 0, idx };
}

export default function EvaluationPage() {
  const { models, dsId } = useDS();
  const list = models?.datasets[dsId] ?? [];
  const [tab, setTab] = useState<Tab>("roc");
  const [shown, setShown] = useState<string[]>([]);
  const [sel, setSel] = useState<string>("hqst");
  const [thr, setThr] = useState<number>(0.5);
  const [costRatio, setCostRatio] = useState<number>(5);

  useEffect(() => {
    if (!list.length) return;
    setShown(list.filter((m) => m.roc.fpr.length > 2).map((m) => m.key));
    const first = list.find((m) => m.key === "hqst") ?? list[0];
    setSel(first.key);
    setThr(first.threshold ?? 0.5);
  }, [dsId, models]); // eslint-disable-line react-hooks/exhaustive-deps

  const model = list.find((m) => m.key === sel) ?? list[0];
  const res = useMemo(() => (model ? atThreshold(model, thr) : null), [model, thr]);

  const optimal = useMemo(() => {
    if (!model) return null;
    const { fpr, tpr, thresholds } = model.roc;
    const P = model.test.positive_count ?? 0, N = model.test.negative_count ?? 0;
    let best = { cost: Infinity, thr: 0.5 };
    for (let i = 0; i < thresholds.length; i++) {
      const th = thresholds[i];
      if (th == null) continue;
      const cost = costRatio * (1 - tpr[i]) * P + fpr[i] * N;
      if (cost < best.cost) best = { cost, thr: th };
    }
    return best;
  }, [model, costRatio]);

  if (!models) return <Loading what="evaluation data" />;
  if (!list.length) {
    return (
      <div>
        <PageTitle title="Evaluation" />
        <Empty title="No model results for this dataset yet">
          Train on the real data first: <div className="mt-2"><Code>python scripts/run_real_experiments.py</Code></div>
        </Empty>
      </div>
    );
  }

  const toggle = (k: string) => setShown((s) => (s.includes(k) ? s.filter((x) => x !== k) : [...s, k]));
  const active = list.filter((m) => shown.includes(m.key));
  const cost = res && model ? costRatio * res.fn + res.fp : 0;
  const total = (model?.test.positive_count ?? 0) + (model?.test.negative_count ?? 0);
  const baseRate = total ? (model!.test.positive_count ?? 0) / total : 0;

  return (
    <div>
      <PageTitle
        title="Evaluation"
        subtitle="Curves are computed on the held-out test period. The threshold explorer shows the real operational trade-off between missed floods and false alarms."
        right={dsId === "real" ? <Badge tone="green">Real data</Badge> : <Badge tone="amber">Synthetic data</Badge>}
      />

      <Card>
        <CardHeader
          title="Curves"
          right={
            <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-medium">
              {([["roc", "ROC"], ["pr", "Precision-Recall"], ["cal", "Calibration"]] as [Tab, string][]).map(([k, l]) => (
                <button key={k} onClick={() => setTab(k)} className={`rounded-md px-3 py-1.5 ${tab === k ? "bg-white text-slate-900 shadow-sm" : "text-slate-500"}`}>{l}</button>
              ))}
            </div>
          }
        />
        <div className="flex flex-wrap gap-2 px-5 pt-4">
          {list.map((m) => (
            <button key={m.key} onClick={() => toggle(m.key)} className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs ring-1 ${shown.includes(m.key) ? "bg-white text-slate-800 ring-slate-300" : "bg-slate-50 text-slate-400 ring-slate-200"}`}>
              <i className="h-2.5 w-2.5 rounded-full" style={{ background: shown.includes(m.key) ? MODEL_COLORS[m.key] : "#cbd5e1" }} />
              {m.name}
              <span className="tabular-nums text-slate-400">{tab === "pr" ? fmt(m.test.pr_auc, 2) : fmt(m.test.roc_auc, 2)}</span>
            </button>
          ))}
        </div>
        <div className="h-[380px] p-4">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" dataKey="x" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: tab === "roc" ? "False positive rate" : tab === "pr" ? "Recall" : "Mean predicted probability", position: "insideBottom", offset: -10, fontSize: 11 }} />
              <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: tab === "roc" ? "True positive rate" : tab === "pr" ? "Precision" : "Observed flood rate", angle: -90, position: "insideLeft", fontSize: 11 }} />
              <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v: number) => v.toFixed(3)} labelFormatter={(l) => `x = ${Number(l).toFixed(3)}`} />
              {tab === "roc" && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94a3b8" strokeDasharray="4 4" />}
              {tab === "cal" && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94a3b8" strokeDasharray="4 4" />}
              {tab === "pr" && <ReferenceLine y={baseRate} stroke="#94a3b8" strokeDasharray="4 4" label={{ value: "base rate", fontSize: 10, fill: "#94a3b8" }} />}
              {active.map((m) => {
                const data =
                  tab === "roc" ? m.roc.fpr.map((x, i) => ({ x, y: m.roc.tpr[i] }))
                  : tab === "pr" ? m.pr.recall.map((x, i) => ({ x, y: m.pr.precision[i] }))
                  : m.calibration.bin_centers.map((x, i) => ({ x, y: m.calibration.empirical_rates[i] })).filter((p) => p.y !== null);
                return <Line key={m.key} data={data as any} dataKey="y" name={m.name} stroke={MODEL_COLORS[m.key]} dot={tab === "cal"} strokeWidth={2} isAnimationActive={false} type={tab === "cal" ? "linear" : "monotone"} />;
              })}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>

      {model && res && (
        <Card className="mt-6">
          <CardHeader
            title="Threshold explorer"
            subtitle="A missed flood is usually far costlier than a false alarm. Move the threshold to see the trade-off."
            right={
              <select value={sel} onChange={(e) => { setSel(e.target.value); const m = list.find((x) => x.key === e.target.value); if (m?.threshold != null) setThr(m.threshold); }} className="rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs">
                {list.map((m) => <option key={m.key} value={m.key}>{m.name}</option>)}
              </select>
            }
          />
          <div className="grid gap-8 p-5 lg:grid-cols-2">
            <div className="space-y-6">
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-700">Decision threshold: <b className="tabular-nums">{thr.toFixed(3)}</b></span>
                  <span className="flex gap-2">
                    {model.threshold != null && <button onClick={() => setThr(model.threshold!)} className="rounded-md bg-slate-100 px-2 py-1 text-slate-600 hover:bg-slate-200">validation-selected ({model.threshold.toFixed(2)})</button>}
                    {optimal && <button onClick={() => setThr(optimal.thr)} className="rounded-md bg-cyan-50 px-2 py-1 text-cyan-800 hover:bg-cyan-100">cost-optimal ({optimal.thr.toFixed(2)})</button>}
                  </span>
                </div>
                <input type="range" min={0} max={1} step={0.005} value={thr} onChange={(e) => setThr(+e.target.value)} className="w-full" />
              </div>
              <div>
                <div className="mb-1 text-xs font-medium text-slate-700">Cost of a missed flood vs. a false alarm: <b>{costRatio}:1</b></div>
                <input type="range" min={1} max={30} step={1} value={costRatio} onChange={(e) => setCostRatio(+e.target.value)} className="w-full" />
              </div>
              <div className="grid grid-cols-4 gap-3 text-center">
                {[["Precision", res.precision], ["Recall", res.recall], ["F1", res.f1], ["False-alarm rate", res.fpr]].map(([l, v]) => (
                  <div key={l as string} className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200">
                    <div className="text-[10px] uppercase tracking-wide text-slate-500">{l as string}</div>
                    <div className="mt-1 text-lg font-bold tabular-nums text-slate-900">{((v as number) * 100).toFixed(0)}%</div>
                  </div>
                ))}
              </div>
            </div>

            <div>
              <div className="mx-auto grid max-w-sm grid-cols-[auto_1fr_1fr] items-stretch gap-1.5 text-center text-xs">
                <div />
                <div className="pb-1 font-medium text-slate-500">Predicted: no flood</div>
                <div className="pb-1 font-medium text-slate-500">Predicted: flood</div>
                <div className="flex items-center justify-end pr-2 font-medium text-slate-500 [writing-mode:vertical-rl] rotate-180">Actual: no flood</div>
                <div className="rounded-xl bg-emerald-50 p-5 ring-1 ring-emerald-200"><div className="text-2xl font-bold tabular-nums text-emerald-800">{Math.round(res.tn)}</div><div className="text-emerald-700">true negative</div></div>
                <div className="rounded-xl bg-amber-50 p-5 ring-1 ring-amber-200"><div className="text-2xl font-bold tabular-nums text-amber-800">{Math.round(res.fp)}</div><div className="text-amber-700">false alarm</div></div>
                <div className="flex items-center justify-end pr-2 font-medium text-slate-500 [writing-mode:vertical-rl] rotate-180">Actual: flood</div>
                <div className="rounded-xl bg-rose-50 p-5 ring-1 ring-rose-200"><div className="text-2xl font-bold tabular-nums text-rose-800">{Math.round(res.fn)}</div><div className="text-rose-700">missed flood</div></div>
                <div className="rounded-xl bg-emerald-50 p-5 ring-1 ring-emerald-200"><div className="text-2xl font-bold tabular-nums text-emerald-800">{Math.round(res.tp)}</div><div className="text-emerald-700">hit</div></div>
              </div>
              <p className="mt-4 text-center text-xs text-slate-500">
                Weighted cost at this threshold: <b className="tabular-nums text-slate-800">{Math.round(cost).toLocaleString()}</b>
                {optimal && <> · minimum possible: <b className="tabular-nums">{Math.round(optimal.cost).toLocaleString()}</b></>}
              </p>
              <p className="mt-1 text-center text-[11px] text-slate-400">Reconstructed from the saved ROC curve (≈400 points) and test-set class counts.</p>
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}
