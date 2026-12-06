import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: { 950: "#0b1220", 900: "#0f172a", 800: "#162033", 700: "#1e293b" },
        brand: { 50: "#ecfeff", 100: "#cffafe", 400: "#22d3ee", 500: "#06b6d4", 600: "#0891b2", 700: "#0e7490" },
      },
      boxShadow: { card: "0 1px 2px rgba(15,23,42,.05), 0 4px 16px rgba(15,23,42,.06)" },
    },
  },
  plugins: [],
};
export default config;
