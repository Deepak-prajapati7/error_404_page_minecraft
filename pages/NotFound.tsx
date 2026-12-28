import { useRef, useState } from "react";
import type { AgentController, FpsCap, QualityPreset } from "../agent/minecraftAgent";
import { ParticleAgent } from "../components/ParticleAgent";

const QUALITY_OPTIONS: Array<{ value: QualityPreset | "auto"; label: string }> = [
  { value: "low", label: "Low Power" },
  { value: "balanced", label: "Balanced" },
  { value: "high", label: "High" },
  { value: "ultra", label: "Ultra" },
  { value: "auto", label: "Auto" },
];

const FPS_OPTIONS: FpsCap[] = [30, 45, 60];

export function NotFound() {
  const ctrlRef = useRef<AgentController | null>(null);
  const [quality, setQuality] = useState<QualityPreset | "auto">("balanced");
  const [fpsCap, setFpsCap] = useState<FpsCap>(60);
  const [panelOpen, setPanelOpen] = useState(false);

  return (
    <main className="mc-app mc-404">
      <ParticleAgent
        state="mining"
        quality={quality}
        fpsCap={fpsCap}
        onControllerReady={(c) => {
          ctrlRef.current = c;
        }}
        className="mc-canvas"
      />
      <div className="mc-404-shade" aria-hidden="true" />
      <a className="mc-btn" href="/">
        Back to Home
      </a>

      <div className="mc-hud">
        <button
          type="button"
          className="mc-hud-toggle"
          onClick={() => setPanelOpen((v) => !v)}
          aria-expanded={panelOpen}
          aria-label="Shader and performance settings"
        >
          {fpsCap} FPS · {quality === "auto" ? "Auto" : quality}
        </button>

        {panelOpen && (
          <div className="mc-hud-panel" role="region" aria-label="Graphics and physics settings">
            <div className="mc-hud-row">
              <span className="mc-hud-label">Quality</span>
              <div className="mc-hud-pills">
                {QUALITY_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    className={`mc-pill ${quality === opt.value ? "is-active" : ""}`}
                    onClick={() => setQuality(opt.value)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mc-hud-row">
              <span className="mc-hud-label">FPS Cap</span>
              <div className="mc-hud-pills">
                {FPS_OPTIONS.map((fps) => (
                  <button
                    key={fps}
                    type="button"
                    className={`mc-pill ${fpsCap === fps ? "is-active" : ""}`}
                    onClick={() => setFpsCap(fps)}
                  >
                    {fps}
                  </button>
                ))}
              </div>
            </div>

            <div className="mc-hud-row mc-hud-actions">
              <button
                type="button"
                className="mc-pill"
                onClick={() => ctrlRef.current?.applyImpulse(-6.5, 2.5)}
              >
                Test Slosh &amp; Swing
              </button>
            </div>
          </div>
        )}
      </div>

      <header className="mc-hero-title">
        <p className="mc-404-sub">Error 404</p>
        <h1 className="mc-404-code" aria-label="Error 404">
          4<span className="mc-404-zero">0</span>4
        </h1>
        <p className="mc-404-title">Page Not Found</p>
      </header>
    </main>
  );
}
