export type Confusion = { tn: number; fp: number; fn: number; tp: number };

export type Metrics = {
  roc_auc: number | null;
  pr_auc: number | null;
  brier: number | null;
  f1: number | null;
  precision: number | null;
  recall: number | null;
  accuracy: number | null;
  positive_count: number | null;
  negative_count: number | null;
  mean_probability: number | null;
  confusion: Confusion | null;
};

export type ModelEntry = {
  key: string;
  name: string;
  family: string;
  dir: string;
  threshold: number | null;
  test: Metrics;
  val: Metrics;
  roc: { fpr: number[]; tpr: number[]; thresholds: (number | null)[] };
  pr: { precision: number[]; recall: number[]; thresholds: (number | null)[] };
  calibration: { bin_centers: number[]; empirical_rates: (number | null)[]; counts: number[] };
};

export type ParityRun = {
  seeds: (number | null)[];
  roc_auc: (number | null)[];
  pr_auc: (number | null)[];
  brier: (number | null)[];
  f1: (number | null)[];
};

export type ModelsFile = {
  generated_utc: string;
  datasets: { synthetic: ModelEntry[]; real: ModelEntry[] };
  parity: Record<string, ParityRun> | null;
};

export type FeatureSeries = { label: string; unit: string; values: number[][] };

export type Dataset = {
  id: "synthetic" | "real";
  title: string;
  kind: "synthetic" | "real";
  rows: number;
  cols: number;
  nDays: number;
  seqLen: number;
  dates: string[] | null;
  lat: number[];
  lon: number[];
  elevation: number[];
  features: Record<string, FeatureSeries>;
  labels: number[][];
  risk: number[][];
  splits: { train: [number, number]; val: [number, number]; test: [number, number] };
  labelRate: number;
  eventWindow?: [number, number] | null;
  eventName?: string | null;
  meta?: { description?: string; region?: string; period?: string[]; seed?: number; file?: string; bbox?: Record<string, number> };
};

export type IndexFile = {
  datasets: { id: "synthetic" | "real"; title: string; kind: string }[];
  hasRealModels: boolean;
  hasRealManifest: boolean;
  predictions: string[];
  generated_utc: string;
};

export type Source = {
  id: string;
  name: string;
  provider: string;
  variables: string;
  resolution: string;
  url: string;
  licence: string;
  citation: string;
};

export type Manifest = {
  script_version: string;
  generated_utc: string;
  dataset: {
    region_name: string;
    bbox: { lat_min: number; lat_max: number; lon_min: number; lon_max: number };
    period: string[];
    baseline: string[];
    n_days: number;
    rows: number;
    cols: number;
    n_nodes: number;
    event_name: string;
    event_window: string[];
    npz_file: string;
    label_definition: string;
    label_percentile: number;
    label_rate: { overall: number; train: number; val: number; test: number };
    feature_names: string[];
  };
  sources: Source[];
  validation: Record<string, number>;
  requests: { tag: string; url: string; retrieved_utc: string; bytes: number; sha256: string }[];
  limitations: string[];
  files: { path: string; bytes: number; sha256: string }[];
  n_api_requests?: number;
};

export type Predictions = {
  datasetId: string;
  firstDay: number;
  models: Record<string, { name: string; threshold: number; probs: number[][] }>;
};
