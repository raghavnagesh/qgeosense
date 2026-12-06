export type RGB = [number, number, number];

function lerp(a: RGB, b: RGB, t: number): RGB {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function ramp(stops: RGB[], t: number): string {
  const x = Math.min(1, Math.max(0, isFinite(t) ? t : 0)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const c = lerp(stops[i], stops[i + 1], x - i);
  return `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
}

const RISK: RGB[] = [[34, 197, 94], [250, 204, 21], [249, 115, 22], [185, 28, 28]];
const BLUE: RGB[] = [[239, 246, 255], [147, 197, 253], [37, 99, 235], [23, 37, 84]];

export const riskColor = (t: number) => ramp(RISK, t);
export const blueColor = (t: number) => ramp(BLUE, t);
export const labelColor = (v: number) => (v >= 0.5 ? "rgb(220,38,38)" : "rgb(226,232,240)");

export const MODEL_COLORS: Record<string, string> = {
  rf: "#94a3b8",
  xgb: "#f59e0b",
  gru: "#10b981",
  gnn: "#8b5cf6",
  hqst: "#0891b2",
  hqst_quantum: "#e11d48",
};

export const fmt = (v: number | null | undefined, d = 3) =>
  v === null || v === undefined || Number.isNaN(v) ? "-" : v.toFixed(d);
