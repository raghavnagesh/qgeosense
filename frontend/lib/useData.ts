"use client";
import { useEffect, useState } from "react";

const cache = new Map<string, Promise<any | null>>();

export function fetchJson<T>(url: string): Promise<T | null> {
  if (!cache.has(url)) {
    cache.set(
      url,
      fetch(url)
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null)
    );
  }
  return cache.get(url) as Promise<T | null>;
}

/** Loads a JSON file from /public. Returns data=null (not an error) if the file does not exist. */
export function useJson<T>(url: string | null) {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState<boolean>(!!url);
  useEffect(() => {
    let alive = true;
    if (!url) {
      setData(null);
      setLoading(false);
      return;
    }
    setLoading(true);
    fetchJson<T>(url).then((d) => {
      if (alive) {
        setData(d);
        setLoading(false);
      }
    });
    return () => {
      alive = false;
    };
  }, [url]);
  return { data, loading };
}
