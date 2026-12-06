"use client";
import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Architecture } from "@/components/Architecture";
import { useDS } from "@/components/DataSource";
import { Badge, Card, CardHeader, Code, Empty, Loading, PageTitle, Stat } from "@/components/ui";
import { MODEL_COLORS, fmt } from "@/lib/colors";

const METRICS = [
  { key: "roc_auc", label: "ROC-AUC", higher: true },
  { key: "pr_auc", label: "PR-AUC", higher: true },
  { key: "f1", label: "F1", higher: true },
  { key: "brier", label: "Brier (lower is better)", higher: false },
] as const;

const CORE_METRICS = [
  { key: "roc_auc", label: "ROC-AUC", color: "#0891b2" },
  { key: "pr_auc", label: "PR-AUC", color: "#8b5cf6" },
  { key: "f1", label: "F1", color: "#10b981" },
] as const;

function metricHeat(value: number | null, values: (number | null)[], higherIsBetter = true) {
  if (value == null) return { backgroundColor: "#f8fafc", color: "#94a3b8" };
  const sorted = values.filter((v): v is number => v != null).sort((a, b) => higherIsBetter ? b - a : a - b);
  const rank = sorted.findIndex((v) => Math.abs(v - value) < 1e-10);
  const strength = sorted.length <= 1 ? 1 : 1 - Math.max(0, rank) / (sorted.length - 1);
  return { backgroundColor: `rgba(16, 185, 129, ${0.06 + strength * 0.2})`, color: "#0f172a" };
}

export default function ModelsPage() {
  const { models, dsId, dataset } = useDS();
  const [metric, setMetric] = useState<(typeof METRICS)[number]["key"]>("roc_auc");
  const [crossMetric, setCrossMetric] = useState<"roc_auc" | "pr_auc">("roc_auc");

  const list = models?.datasets[dsId] ?? [];
  const rows = useMemo(() => {
    const m = METRICS.find((x) => x.key === metric)!;
    return [...list].sort((a, b) => {
      const av = a.test[metric] ?? -Infinity, bv = b.test[metric] ?? -Infinity;
      return m.higher ? bv - av : av - bv;
    });
  }, [list, metric]);

  if (!models) return <Loading what="model results" />;

  if (list.length === 0) {
    return (
      <div>
        <PageTitle title="Model benchmark" />
        <Empty title="No model results for the real dataset yet">
          Train the models on the downloaded real data, then reload this page:
          <div className="mt-3 flex flex-col items-center gap-2">
            <Code>python scripts/run_real_experiments.py</Code>
          </div>
        </Empty>
      </div>
    );
  }

  const get = (k: string) => list.find((m) => m.key === k);
  const hq = get("hqst"), hqq = get("hqst_quantum");
  const d = (a: number | null | undefined, b: number | null | undefined) => (a == null || b == null ? null : a - b);
  const dRoc = d(hqq?.test.roc_auc, hq?.test.roc_auc);
  const dPr = d(hqq?.test.pr_auc, hq?.test.pr_auc);
  const dBr = d(hqq?.test.brier, hq?.test.brier);
  const verdict =
    dRoc == null ? null
    : Math.abs(dRoc) < 0.01 ? { tone: "amber" as const, text: "No meaningful difference: the quantum head is within ±0.01 ROC-AUC of its classical twin." }
    : dRoc > 0 ? { tone: "green" as const, text: "The quantum head scores higher here. Check multiple seeds before claiming an advantage." }
    : { tone: "red" as const, text: "The quantum head scores lower than the classical head on this data." };

  const best = rows[0];
  const parity = models.parity;
  const bestFor = (key: "roc_auc" | "pr_auc" | "f1") =>
    [...list].sort((a, b) => (b.test[key] ?? -Infinity) - (a.test[key] ?? -Infinity))[0];
  const bestBrier = [...list].sort((a, b) => (a.test.brier ?? Infinity) - (b.test.brier ?? Infinity))[0];
  const testCount = Math.max(...list.map((m) => (m.test.positive_count ?? 0) + (m.test.negative_count ?? 0)));
  const coreRows = list.map((m) => ({
    name: m.name.replace(" (", "\n("),
    key: m.key,
    roc_auc: m.test.roc_auc,
    pr_auc: m.test.pr_auc,
    f1: m.test.f1,
  }));
  const brierRows = [...list].sort((a, b) => (a.test.brier ?? Infinity) - (b.test.brier ?? Infinity));
  const crossRows = [...new Set([...models.datasets.synthetic, ...models.datasets.real].map((m) => m.key))].map((key) => {
    const synthetic = models.datasets.synthetic.find((m) => m.key === key);
    const real = models.datasets.real.find((m) => m.key === key);
    return {
      name: synthetic?.name ?? real?.name ?? key,
      key,
      synthetic: synthetic?.test[crossMetric] ?? null,
      real: real?.test[crossMetric] ?? null,
    };
  });

  const exportCsv = () => {
    const columns = ["model", "family", "roc_auc", "pr_auc", "f1", "precision", "recall", "brier", "threshold"];
    const escape = (value: string | number | null | undefined) => {
      const text = value == null ? "" : String(value);
      return `"${text.replace(/"/g, '""')}"`;
    };
    const content = [
      columns.join(","),
      ...rows.map((m) => [
        m.name, m.family, m.test.roc_auc, m.test.pr_auc, m.test.f1,
        m.test.precision, m.test.recall, m.test.brier, m.threshold,
      ].map(escape).join(",")),
    ].join("\r\n");
    const url = URL.createObjectURL(new Blob([content], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `qgeosense-${dsId}-model-comparison.csv`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div>
      <PageTitle
        title="Model benchmark"
        subtitle={`All models share the same chronological split, features and validation-selected threshold. Results on the held-out test period of the ${dsId === "real" ? "real" : "synthetic"} dataset${dataset ? ` (${dataset.title})` : ""}.`}
        right={dsId === "real" ? <Badge tone="green">Real data</Badge> : <Badge tone="amber">Synthetic data</Badge>}
      />

      <section aria-label="Benchmark highlights" className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {([
          ["Best ROC-AUC", bestFor("roc_auc"), "roc_auc"],
          ["Best PR-AUC", bestFor("pr_auc"), "pr_auc"],
          ["Best F1", bestFor("f1"), "f1"],
          ["Lowest Brier", bestBrier, "brier"],
        ] as const).map(([label, model, key]) => (
          <Stat
            key={label}
            label={label}
            value={fmt(model?.test[key])}
            hint={model?.name ?? "No score available"}
            accent="text-brand-700"
          />
        ))}
      </section>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <Card>
          <CardHeader
            title="Leaderboard"
            subtitle="Threshold-independent ranking quality matters most for rare events."
            right={
              <div className="flex items-center gap-2">
              <select value={metric} onChange={(e) => setMetric(e.target.value as any)} className="rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs">
                {METRICS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
              </select>
              <button onClick={exportCsv} className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
                Export CSV
              </button>
              </div>
            }
          />
          <div className="h-72 p-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rows.map((r) => ({ name: r.name.replace(" (", "\n("), key: r.key, value: r.test[metric] }))} layout="vertical" margin={{ left: 20, right: 30 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e2e8f0" />
                <XAxis type="number" domain={metric === "brier" ? [0, 0.3] : [0.4, 1]} tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={150} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: number) => v?.toFixed(4)} contentStyle={{ fontSize: 12 }} />
                <Bar dataKey="value" radius={[0, 6, 6, 0]} isAnimationActive={false}>
                  {rows.map((r) => <Cell key={r.key} fill={MODEL_COLORS[r.key] ?? "#64748b"} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="overflow-x-auto px-3 pb-4">
            <table className="w-full text-left text-xs">
              <thead className="text-slate-500">
                <tr className="border-b border-slate-200">
                  <th className="px-2 py-2">Model</th><th className="px-2">ROC-AUC</th><th className="px-2">PR-AUC</th><th className="px-2">F1</th>
                  <th className="px-2">Precision</th><th className="px-2">Recall</th><th className="px-2">Brier</th><th className="px-2">Thr.</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.key} className={`border-b border-slate-100 ${r.key === best?.key ? "bg-cyan-50/60" : ""}`}>
                    <td className="px-2 py-2 font-medium text-slate-800">
                      <i className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: MODEL_COLORS[r.key] }} />{r.name}
                    </td>
                    <td className="px-2 tabular-nums">{fmt(r.test.roc_auc)}</td>
                    <td className="px-2 tabular-nums">{fmt(r.test.pr_auc)}</td>
                    <td className="px-2 tabular-nums">{fmt(r.test.f1)}</td>
                    <td className="px-2 tabular-nums">{fmt(r.test.precision)}</td>
                    <td className="px-2 tabular-nums">{fmt(r.test.recall)}</td>
                    <td className="px-2 tabular-nums">{fmt(r.test.brier)}</td>
                    <td className="px-2 tabular-nums">{fmt(r.threshold, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader title="Does the quantum head help?" subtitle="HQST-Quantum vs. its classical twin (same backbone)" />
            <div className="p-5">
              {hq && hqq ? (
                <>
                  <div className="grid grid-cols-3 gap-3 text-center">
                    {[["ROC-AUC", dRoc, true], ["PR-AUC", dPr, true], ["Brier", dBr, false]].map(([l, v, hi]) => {
                      const val = v as number | null;
                      const good = val == null ? null : hi ? val > 0 : val < 0;
                      return (
                        <div key={l as string} className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200">
                          <div className="text-[11px] uppercase tracking-wide text-slate-500">Δ {l as string}</div>
                          <div className={`mt-1 text-xl font-bold tabular-nums ${val == null ? "text-slate-400" : Math.abs(val) < 0.005 ? "text-slate-700" : good ? "text-emerald-600" : "text-rose-600"}`}>
                            {val == null ? "-" : (val > 0 ? "+" : "") + val.toFixed(3)}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  {verdict && <div className="mt-4"><Badge tone={verdict.tone}>{verdict.text}</Badge></div>}
                  <p className="mt-3 text-xs leading-relaxed text-slate-500">
                    Consistent with the literature (Bowles et al., 2024): small quantum heads rarely beat well-tuned classical models. The value of this study is a fair, reproducible comparison.
                  </p>
                </>
              ) : <p className="text-sm text-slate-500">Both HQST variants are needed for this comparison.</p>}
            </div>
          </Card>

          {parity && dsId === "synthetic" && (
            <Card>
              <CardHeader title="Multi-seed parity study" subtitle="Test ROC-AUC across training seeds (synthetic data)" />
              <div className="overflow-x-auto p-4">
                <table className="w-full text-left text-xs">
                  <thead className="text-slate-500"><tr className="border-b"><th className="py-1.5">Variant</th><th>Seeds</th><th>ROC-AUC per seed</th></tr></thead>
                  <tbody>
                    {Object.entries(parity).map(([k, p]) => (
                      <tr key={k} className="border-b border-slate-100">
                        <td className="py-1.5 font-medium">{k.replace(/_/g, " ")}</td>
                        <td>{p.seeds.join(", ")}</td>
                        <td className="tabular-nums">{p.roc_auc.map((v) => fmt(v)).join(" · ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="px-5 pb-4 text-xs leading-relaxed text-amber-700">
                Note: identical scores across seeds suggest the seed does not change the training outcome, and a variant stuck at 0.500 ROC-AUC is a constant predictor. Treat this table as a reproducibility check, not as evidence of variance.
              </p>
            </Card>
          )}
        </div>
      </div>

      <section aria-label="Comparative performance analytics" className="mt-6 space-y-6">
        <div className="grid gap-6 xl:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
          <Card>
            <CardHeader
              title="Performance profile"
              subtitle="Threshold-independent ranking scores alongside F1 at each model's validation-selected threshold."
            />
            <div className="h-[340px] p-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={coreRows} layout="vertical" margin={{ top: 4, right: 20, bottom: 4, left: 8 }} barGap={2}>
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e2e8f0" />
                  <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="name" width={145} tick={{ fontSize: 10 }} />
                  <Tooltip formatter={(v: number) => v?.toFixed(3)} contentStyle={{ fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {CORE_METRICS.map((m) => <Bar key={m.key} dataKey={m.key} name={m.label} fill={m.color} radius={[0, 4, 4, 0]} isAnimationActive={false} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card>
            <CardHeader title="Probability reliability" subtitle="Brier score: lower is better; summarizes probability error." />
            <div className="h-[340px] p-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={brierRows.map((m) => ({ name: m.name, key: m.key, value: m.test.brier }))} layout="vertical" margin={{ top: 4, right: 20, bottom: 4, left: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e2e8f0" />
                  <XAxis type="number" domain={[0, Math.max(0.4, Math.ceil(Math.max(...brierRows.map((m) => m.test.brier ?? 0)) * 10) / 10)]} tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="name" width={145} tick={{ fontSize: 10 }} />
                  <Tooltip formatter={(v: number) => v?.toFixed(3)} contentStyle={{ fontSize: 12 }} />
                  <Bar dataKey="value" name="Brier score" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                    {brierRows.map((m) => <Cell key={m.key} fill={MODEL_COLORS[m.key] ?? "#64748b"} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>

        <Card>
          <CardHeader
            title="Across-dataset comparison"
            subtitle="Same model families on synthetic and real pilot data. Use the dataset switch above to explore each benchmark in detail."
            right={
              <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-medium">
                {(["roc_auc", "pr_auc"] as const).map((key) => (
                  <button key={key} onClick={() => setCrossMetric(key)} className={`rounded-md px-3 py-1.5 ${crossMetric === key ? "bg-white text-slate-900 shadow-sm" : "text-slate-500"}`}>
                    {key === "roc_auc" ? "ROC-AUC" : "PR-AUC"}
                  </button>
                ))}
              </div>
            }
          />
          <div className="h-[340px] p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={crossRows} margin={{ top: 12, right: 18, bottom: 45, left: 4 }} barGap={4}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
                <XAxis dataKey="name" angle={-18} textAnchor="end" interval={0} height={70} tick={{ fontSize: 10 }} />
                <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                <Tooltip formatter={(v: number) => v?.toFixed(3)} contentStyle={{ fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="synthetic" name="Synthetic" fill="#94a3b8" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="real" name="Real pilot" fill="#0891b2" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="px-5 pb-4 text-xs leading-relaxed text-amber-800">
            Interpret this comparison cautiously: the synthetic and real datasets use different label-generation processes, class balances, and domains. It is a side-by-side benchmark, not evidence that performance transfers between settings.
          </p>
        </Card>

        <Card>
          <CardHeader
            title="Metric comparison matrix"
            subtitle={`Held-out test metrics across ${list.length} models${testCount ? ` · ${testCount.toLocaleString()} test cell-days per model` : ""}. Green tint indicates a stronger relative score within this dataset; Brier is reversed.`}
          />
          <div className="overflow-x-auto p-4">
            <table className="w-full min-w-[760px] text-left text-xs">
              <thead className="text-slate-500">
                <tr className="border-b border-slate-200">
                  <th className="px-2 py-2">Model</th>
                  {[
                    ["roc_auc", "ROC-AUC", true],
                    ["pr_auc", "PR-AUC", true],
                    ["f1", "F1", true],
                    ["precision", "Precision", true],
                    ["recall", "Recall", true],
                    ["brier", "Brier ↓", false],
                  ].map(([key, label]) => <th key={key as string} className="px-2 py-2">{label as string}</th>)}
                  <th className="px-2 py-2">Threshold</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((m) => (
                  <tr key={m.key} className="border-b border-slate-100">
                    <td className="whitespace-nowrap px-2 py-2 font-medium text-slate-800">
                      <i className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: MODEL_COLORS[m.key] ?? "#64748b" }} />
                      {m.name}
                    </td>
                    {([
                      ["roc_auc", true], ["pr_auc", true], ["f1", true],
                      ["precision", true], ["recall", true], ["brier", false],
                    ] as const).map(([key, higher]) => (
                      <td key={key} style={metricHeat(m.test[key], list.map((entry) => entry.test[key]), higher)} className="px-2 py-2 font-mono tabular-nums">
                        {fmt(m.test[key])}
                      </td>
                    ))}
                    <td className="px-2 py-2 font-mono tabular-nums">{fmt(m.threshold, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="mt-3 flex items-center gap-2 text-[11px] text-slate-500">
              <span className="inline-block h-3 w-6 rounded bg-emerald-500/25" />
              Stronger within this dataset
            </div>
          </div>
        </Card>
      </section>

      <Card className="mt-6">
        <CardHeader title="HQST architecture" subtitle="Two streams (temporal + spatial) fused, then either a classical MLP head or a 4-qubit variational circuit." />
        <div className="p-5"><Architecture /></div>
      </Card>
    </div>
  );
}
