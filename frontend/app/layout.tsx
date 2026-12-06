import "./globals.css";
import type { Metadata } from "next";
import { DataSourceProvider } from "@/components/DataSource";
import { Shell } from "@/components/Shell";

export const metadata: Metadata = {
  title: "QGeoSense - Quantum-enhanced flood risk dashboard",
  description: "Spatio-temporal flood risk prediction with GRU, GNN and a 4-qubit variational head",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <DataSourceProvider>
          <Shell>{children}</Shell>
        </DataSourceProvider>
      </body>
    </html>
  );
}
