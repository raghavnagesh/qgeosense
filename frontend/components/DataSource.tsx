"use client";
import React, { createContext, useContext, useEffect, useMemo, useState } from "react";
import { useJson } from "@/lib/useData";
import type { Dataset, IndexFile, ModelsFile } from "@/lib/types";

type Ctx = {
  index: IndexFile | null;
  dsId: "synthetic" | "real";
  setDsId: (id: "synthetic" | "real") => void;
  dataset: Dataset | null;
  datasetLoading: boolean;
  models: ModelsFile | null;
  hasReal: boolean;
};

const C = createContext<Ctx | null>(null);

export function DataSourceProvider({ children }: { children: React.ReactNode }) {
  const { data: index } = useJson<IndexFile>("/data/index.json");
  const [dsId, setDsId] = useState<"synthetic" | "real">("synthetic");
  const hasReal = !!index?.datasets.some((d) => d.id === "real");

  useEffect(() => {
    const saved = typeof window !== "undefined" ? window.localStorage.getItem("qgeo-ds") : null;
    if (saved === "real" && hasReal) setDsId("real");
  }, [hasReal]);

  const set = (id: "synthetic" | "real") => {
    setDsId(id);
    try { window.localStorage.setItem("qgeo-ds", id); } catch {}
  };

  const { data: dataset, loading } = useJson<Dataset>(index ? `/data/datasets/${dsId}.json` : null);
  const { data: models } = useJson<ModelsFile>("/data/models.json");

  const value = useMemo(
    () => ({ index, dsId, setDsId: set, dataset, datasetLoading: loading, models, hasReal }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [index, dsId, dataset, loading, models, hasReal]
  );
  return <C.Provider value={value}>{children}</C.Provider>;
}

export function useDS() {
  const v = useContext(C);
  if (!v) throw new Error("DataSourceProvider missing");
  return v;
}
