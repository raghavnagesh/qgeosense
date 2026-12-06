"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Area, CartesianGrid, ComposedChart, Line, LineChart, ReferenceArea, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Pause, Play, SkipBack } from "lucide-react";
import { useDS } from "@/components/DataSource";
import { HeatGrid, Legend } from "@/components/HeatGrid";
import { Badge, Card, CardHeader, Empty, Loading, PageTitle } from "@/components/ui";
import { blueColor, labelColor, riskColor } from "@/lib/colors";
import { useJson } from "@/lib/useData";
import type { Predictions } from "@/lib/types";

function pct(arr: number[], p: number) {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.floor((p / 100) * (s.length - 1))))];
}

export default function MapPage() {
  const { dataset: ds, datasetLoading, dsId, index } = useDS();
  const hasPred = !!index?.predictions.includes(dsId);
  const { data: preds } = useJson<Predictions>(hasPred ? `/data/predictions_${dsId}.json` : null);

  const [layer, setLayer] = useState<string>("label");
  const [day, setDay] = useState<number>(0);
  const [playing, setPlaying] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  // reset when the dataset changes: start at first test day (most interesting) or event
  useEffect(() => {
    if (!ds) return;
    setLayer("label");
    setPlaying(false);
    const start = ds.eventWindow ? ds.eventWindow[0] : ds.splits.test[0];
    setDay(Math.min(ds.nDays - 1, start));
    setSelected(Math.floor((ds.rows * ds.cols) / 2 + ds.cols / 2));
  }, [ds?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!ds) return;
    if (playing) {
      timer.current = setInterval(() => setDay((d) => (d + 1 >= ds.nDays ? 0 : d + 1)), 220);
    }
    return () => { if (timer.current) clearInterval(timer.current); };
  }, [playing, ds]);

  const featureRanges = useMemo(() => {
    if (!ds) return {} as Record<string, [number, number]>;
    const out: Record<string, [number, number]> = {};
    for (const [k, f] of Object.entries(ds.features)) {
      const flat = f.values.flat();
      out[k] = [pct(flat, 1), pct(flat, 99)];
    }
    return out;
  }, [ds]);

  const series = useMemo(() => {
    if (!ds) return [];
    const rainKey = Object.keys(ds.features)[0];
    return Array.from({ length: ds.nDays }, (_, t) => ({
      t,
      label: ds.dates ? ds.dates[t].slice(5) : `d${t}`,
      rain: ds.features[rainKey].values[t].reduce((a, b) => a + b, 0) / (ds.rows * ds.cols),
      flooded: (ds.labels[t].reduce((a, b) => a + b, 0) / (ds.rows * ds.cols)) * 100,
    }));
  }, [ds]);

  if (datasetLoading || !ds) return <Loading what="map data" />;
  if (!ds.features) return <Empty title="Dataset not available" />;

  const nNodes = ds.rows * ds.cols;
  const featureKeys = Object.keys(ds.features);
  const predKeys = preds ? Object.keys(preds.models) : [];

  const predAt = (key: string, node: number): number | null => {
    if (!preds) return null;
    const k = day - preds.firstDay;
    const arr = preds.models[key]?.probs;
    if (!arr || k < 0 || k >= arr.length) return null;
    return arr[k][node];
  };

  let legend: React.ReactNode;
  let colorAt: (n: number) => string;
  let valueText: (n: number) => string;

  if (layer === "label") {
    colorAt = (n) => labelColor(ds.labels[day][n]);
    valueText = (n) => (ds.labels[day][n] ? "flood" : "no flood");
    legend = <Legend kind="label" />;
  } else if (layer === "risk") {
    colorAt = (n) => riskColor(ds.risk[day][n]);
    valueText = (n) => `risk index ${ds.risk[day][n].toFixed(2)}`;
    legend = <Legend kind="risk" min={0} max={1} />;
  } else if (layer.startsWith("pred:")) {
    const k = layer.slice(5);
    colorAt = (n) => { const p = predAt(k, n); return p === null ? "rgb(241,245,249)" : riskColor(p); };
    valueText = (n) => { const p = predAt(k, n); return p === null ? "no prediction (first 14 days are the input window)" : `predicted probability ${p.toFixed(2)}`; };
    legend = <Legend kind="risk" min={0} max={1} />;
  } else {
    const [lo, hi] = featureRanges[layer] ?? [0, 1];
    const f = ds.features[layer];
    colorAt = (n) => blueColor((f.values[day][n] - lo) / (hi - lo || 1));
    valueText = (n) => `${f.values[day][n]} ${f.unit}`;
    legend = <Legend kind="blue" min={lo} max={hi} unit={f.unit} />;
  }

  const split = day < ds.splits.train[0] ? "input warm-up" : day <= ds.splits.train[1] ? "train" : day <= ds.splits.val[1] ? "validation" : "test";
  const splitTone = split === "test" ? "violet" : split === "validation" ? "cyan" : "slate";
  const inEvent = ds.eventWindow && day >= ds.eventWindow[0] && day <= ds.eventWindow[1];
  const nFlood = ds.labels[day].reduce((a, b) => a + b, 0);
  const focus = hover ?? selected;

  // inspector data: previous 14 days (model input window) for the selected cell
  const w0 = Math.max(0, day - ds.seqLen + 1);
  const cellSeries = selected === null ? [] : Array.from({ length: day - w0 + 1 }, (_, i) => {
    const t = w0 + i;
    const row: Record<string, number | string> = { t, label: ds.dates ? ds.dates[t].slice(5) : `d${t}` };
    for (const k of featureKeys) row[k] = ds.features[k].values[t][selected];
    return row;
  });

  const layerOptions: { value: string; label: string; group: string }[] = [
    { value: "label", label: ds.kind === "real" ? "Flood-proxy label (discharge > p95)" : "Flood label (simulated)", group: "Target" },
    { value: "risk", label: ds.kind === "real" ? "Flood risk index (discharge / threshold)" : "Flood probability (generator)", group: "Target" },
    ...predKeys.map((k) => ({ value: `pred:${k}`, label: `Model prediction: ${preds!.models[k].name}`, group: "Model" })),
    ...featureKeys.map((k) => ({ value: k, label: ds.features[k].label, group: "Input feature" })),
  ];

  return (
    <div>
      <PageTitle
        title="Flood risk map"
        subtitle={`${ds.rows} × ${ds.cols} grid · ${nNodes} cells · ${ds.nDays} days. Scrub or play through time, switch layers, and click any cell to inspect the 14-day window the model sees.`}
        right={ds.kind === "real" ? <Badge tone="green">Real data: {ds.meta?.region ?? ds.title}</Badge> : <Badge tone="amber">Synthetic grid</Badge>}
      />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <Card>
          <CardHeader
            title={ds.dates ? ds.dates[day] : `Day ${day}`}
            subtitle={`${nFlood} of ${nNodes} cells flagged (${((nFlood / nNodes) * 100).toFixed(0)}%)`}
            right={
              <div className="flex flex-wrap items-center justify-end gap-1.5">
                <Badge tone={splitTone as any}>{split}</Badge>
                {inEvent && <Badge tone="red">{ds.eventName ?? "event"}</Badge>}
              </div>
            }
          />
          <div className="space-y-4 p-5">
            <div className="flex flex-wrap items-center gap-3">
              <select
                value={layer}
                onChange={(e) => setLayer(e.target.value)}
                className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
              >
                {["Target", "Model", "Input feature"].map((g) => {
                  const opts = layerOptions.filter((o) => o.group === g);
                  if (!opts.length) return null;
                  return (
                    <optgroup key={g} label={g}>
                      {opts.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
                    </optgroup>
                  );
                })}
              </select>
              {!hasPred && (
                <span className="text-xs text-slate-400" title="Run scripts/export_predictions.py to add model-prediction layers">
                  model layer: not exported yet
                </span>
              )}
            </div>

            <div className="mx-auto w-full max-w-[560px]">
              <HeatGrid rows={ds.rows} cols={ds.cols} colorAt={colorAt} selected={selected} onSelect={setSelected} onHover={setHover} />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              {legend}
              <div className="text-xs text-slate-500">
                {focus !== null ? (
                  <>
                    cell r{Math.floor(focus / ds.cols)}·c{focus % ds.cols} · {ds.lat[focus].toFixed(2)}°N {ds.lon[focus].toFixed(2)}°E · {ds.elevation[focus]} m · <b className="text-slate-800">{valueText(focus)}</b>
                  </>
                ) : "hover a cell"}
              </div>
            </div>

            <div className="flex items-center gap-3">
              <button onClick={() => setPlaying((p) => !p)} className="flex h-9 w-9 items-center justify-center rounded-full bg-slate-900 text-white hover:bg-slate-700" aria-label="play/pause">
                {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 translate-x-px" />}
              </button>
              <button onClick={() => { setPlaying(false); setDay(0); }} className="flex h-9 w-9 items-center justify-center rounded-full bg-slate-100 text-slate-700 hover:bg-slate-200" aria-label="restart">
                <SkipBack className="h-4 w-4" />
              </button>
              <input type="range" min={0} max={ds.nDays - 1} value={day} onChange={(e) => { setPlaying(false); setDay(+e.target.value); }} className="h-2 flex-1" />
              <span className="w-12 text-right text-xs tabular-nums text-slate-500">{day + 1}/{ds.nDays}</span>
            </div>
          </div>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader
              title={selected !== null ? `Cell inspector · r${Math.floor(selected / ds.cols)}·c${selected % ds.cols}` : "Cell inspector"}
              subtitle={selected !== null ? `Model input window: ${cellSeries.length} days ending ${ds.dates ? ds.dates[day] : "day " + day}` : "Click a cell on the map"}
              right={selected !== null ? <Badge tone={ds.labels[day][selected] ? "red" : "green"}>{ds.labels[day][selected] ? "flood" : "no flood"}</Badge> : undefined}
            />
            {selected !== null && (
              <div className="grid grid-cols-2 gap-x-4 gap-y-1 p-5">
                <div className="col-span-2 mb-1 flex flex-wrap gap-x-4 text-xs text-slate-500">
                  <span>lat {ds.lat[selected].toFixed(3)}</span>
                  <span>lon {ds.lon[selected].toFixed(3)}</span>
                  <span>elev {ds.elevation[selected]} m</span>
                  <span>risk {ds.risk[day][selected].toFixed(2)}</span>
                  {predKeys.map((k) => { const p = predAt(k, selected); return p === null ? null : <span key={k} className="font-medium text-slate-700">{k === "hqst" ? "HQST" : "HQST-Q"} p={p.toFixed(2)}</span>; })}
                </div>
                {featureKeys.map((k, i) => (
                  <div key={k} className={i === 0 ? "col-span-2" : ""}>
                    <div className="mb-0.5 flex items-baseline justify-between text-[11px]">
                      <span className="font-medium text-slate-600">{ds.features[k].label}</span>
                      <span className="tabular-nums text-slate-400">{cellSeries.length ? cellSeries[cellSeries.length - 1][k] : ""} {ds.features[k].unit.split(" ")[0]}</span>
                    </div>
                    <div className={i === 0 ? "h-24" : "h-16"}>
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={cellSeries} margin={{ top: 4, right: 4, bottom: 0, left: 0 }}>
                          <YAxis hide domain={["auto", "auto"]} />
                          <XAxis dataKey="label" hide />
                          <Tooltip contentStyle={{ fontSize: 11, padding: "2px 8px" }} formatter={(v: number) => v} labelFormatter={(l) => l} />
                          <Line type="monotone" dataKey={k} stroke={i === 0 ? "#0891b2" : "#64748b"} strokeWidth={1.8} dot={false} isAnimationActive={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>

          <Card>
            <CardHeader title="Whole-domain timeline" subtitle="Mean rainfall and share of cells flagged as flood. The marker follows the slider." />
            <div className="h-56 p-3">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={series} margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="t" tick={{ fontSize: 10 }} tickFormatter={(t) => (ds.dates ? ds.dates[t]?.slice(5) : t)} interval="preserveStartEnd" minTickGap={30} />
                  <YAxis yAxisId="l" tick={{ fontSize: 10 }} />
                  <YAxis yAxisId="r" orientation="right" tick={{ fontSize: 10 }} unit="%" />
                  <Tooltip contentStyle={{ fontSize: 11 }} labelFormatter={(t) => (ds.dates ? ds.dates[t as number] : `day ${t}`)} formatter={(v: number) => v.toFixed(1)} />
                  <ReferenceArea yAxisId="l" x1={ds.splits.test[0]} x2={ds.splits.test[1]} fill="#8b5cf6" fillOpacity={0.07} />
                  {ds.eventWindow && <ReferenceArea yAxisId="l" x1={ds.eventWindow[0]} x2={ds.eventWindow[1]} fill="#ef4444" fillOpacity={0.15} />}
                  <Area yAxisId="l" type="monotone" dataKey="rain" name="mean rainfall" stroke="#0891b2" fill="#06b6d4" fillOpacity={0.25} isAnimationActive={false} />
                  <Line yAxisId="r" type="monotone" dataKey="flooded" name="% cells flooded" stroke="#dc2626" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                  <ReferenceLine yAxisId="l" x={day} stroke="#0f172a" strokeWidth={1.5} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
            <div className="flex flex-wrap gap-4 px-5 pb-4 text-[11px] text-slate-500">
              <span><i className="mr-1 inline-block h-2 w-3 bg-violet-300/60" />test period (unseen by training)</span>
              {ds.eventWindow && <span><i className="mr-1 inline-block h-2 w-3 bg-red-300/70" />{ds.eventName}</span>}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
