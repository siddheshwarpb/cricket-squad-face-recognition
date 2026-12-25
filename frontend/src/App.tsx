import React, { useEffect, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { fetchHealth } from "./api/client";
import { CricketCursor } from "./components/CricketCursor";
import { ScorebugNavbar } from "./components/ScorebugNavbar";
import { Ticker } from "./components/Ticker";
import { DugoutPage } from "./pages/DugoutPage";
import { ModelInsightsPage } from "./pages/ModelInsightsPage";
import { PlayerDossierPage } from "./pages/PlayerDossierPage";
import { ScannerPage } from "./pages/ScannerPage";

export const App: React.FC = () => {
  const [isScanning, setIsScanning] = useState(false);
  const [engineReady, setEngineReady] = useState(false);
  const [enrolledCount, setEnrolledCount] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;

    const pollHealth = () => {
      fetchHealth()
        .then((h) => {
          if (cancelled) return;
          const ready = h.model_loaded && h.classifier_loaded;
          setEngineReady(ready);
          setEnrolledCount(h.enrolled_players);
          if (!ready) {
            timer = window.setTimeout(pollHealth, 1500);
          }
        })
        .catch(() => {
          if (cancelled) return;
          setEngineReady(false);
          timer = window.setTimeout(pollHealth, 1500);
        });
    };

    pollHealth();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  return (
    <BrowserRouter>
      <div className="min-h-screen flex flex-col stadium-pitch-bg text-slate-100">
        <CricketCursor enabled={true} isLoading={isScanning} />

        <ScorebugNavbar
          engineReady={engineReady}
          enrolledCount={enrolledCount}
        />
        <Ticker />

        <main className="flex-1">
          <Routes>
            <Route path="/" element={<ScannerPage onLoadingChange={setIsScanning} />} />
            <Route path="/players" element={<DugoutPage />} />
            <Route path="/player/:id" element={<PlayerDossierPage />} />
            <Route path="/insights" element={<ModelInsightsPage />} />
          </Routes>
        </main>

        <footer className="border-t border-blue-300/20 bg-stadium-navy/95 py-5 text-xs text-slate-300">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4">
            <p>
              <strong className="text-white">PAVILION AI</strong> — Academic AIML Computer Vision Studio.
              Local ONNX inference; ordinary uploads are discarded after processing.
            </p>
            <p className="font-mono text-[11px] text-slate-400">
              InsightFace buffalo_l weights: non-commercial research only • Kaggle dataset attribution unverified
            </p>
          </div>
        </footer>
      </div>
    </BrowserRouter>
  );
};

export default App;
