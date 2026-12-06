"use client";
import React from "react";

type Props = {
  rows: number;
  cols: number;
  colorAt: (node: number) => string;
  selected: number | null;
  onSelect: (node: number) => void;
  onHover: (node: number | null) => void;
};

/** rows x cols grid of coloured cells. Row 0 is drawn at the top (north). */
export function HeatGrid({ rows, cols, colorAt, selected, onSelect, onHover }: Props) {
  const n = rows * cols;
  const cells = [];
  for (let i = 0; i < n; i++) {
    cells.push(
      <button
        key={i}
        aria-label={`cell ${i}`}
        onClick={() => onSelect(i)}
        onMouseEnter={() => onHover(i)}
        onMouseLeave={() => onHover(null)}
        className={`heat-cell aspect-square w-full ${selected === i ? "z-10 scale-110 ring-2 ring-slate-900" : "hover:ring-1 hover:ring-slate-500"}`}
        style={{ backgroundColor: colorAt(i) }}
      />
    );
  }
  return (
    <div
      className="grid gap-px overflow-hidden rounded-xl bg-white p-px ring-1 ring-slate-200"
      style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
      onMouseLeave={() => onHover(null)}
    >
      {cells}
    </div>
  );
}

export function Legend({ kind, min, max, unit }: { kind: "label" | "risk" | "blue"; min?: number; max?: number; unit?: string }) {
  if (kind === "label") {
    return (
      <div className="flex items-center gap-4 text-xs text-slate-600">
        <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-slate-200" /> no flood</span>
        <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-red-600" /> flood</span>
      </div>
    );
  }
  const grad = kind === "risk"
    ? "linear-gradient(90deg, rgb(34,197,94), rgb(250,204,21), rgb(249,115,22), rgb(185,28,28))"
    : "linear-gradient(90deg, rgb(239,246,255), rgb(147,197,253), rgb(37,99,235), rgb(23,37,84))";
  return (
    <div className="flex items-center gap-2 text-xs text-slate-600">
      <span>{min !== undefined ? min.toFixed(kind === "risk" ? 1 : 2) : "0"}</span>
      <i className="h-2.5 w-40 rounded-full" style={{ background: grad }} />
      <span>{max !== undefined ? max.toFixed(kind === "risk" ? 1 : 2) : "1"}</span>
      {unit && <span className="text-slate-400">{unit}</span>}
    </div>
  );
}
