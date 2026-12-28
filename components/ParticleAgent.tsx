import { useEffect, useRef, useState, type CSSProperties } from "react";
import {
  createMinecraftAgent,
  type AgentController,
  type AgentState,
  type FpsCap,
  type QualityPreset,
} from "../agent/minecraftAgent";

export type ParticleAgentProps = {
  /** Which agent activity to show. */
  state?: AgentState;
  /** Optional voice loudness, 0 to 1. When omitted, voice and speaking use a built-in loop. */
  audioLevel?: number;
  quality?: QualityPreset | "auto";
  fpsCap?: FpsCap;
  onControllerReady?: (ctrl: AgentController | null) => void;
  className?: string;
  style?: CSSProperties;
};

/**
 * Minecraft-style 3D cave particle agent with window-inertia water & lantern physics.
 */
export function ParticleAgent({
  state = "idle",
  audioLevel,
  quality = "balanced",
  fpsCap = 60,
  onControllerReady,
  className,
  style,
}: ParticleAgentProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const ctrlRef = useRef<AgentController | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctrl = createMinecraftAgent(canvas, { state, quality, fpsCap });
    if (!ctrl) {
      setFailed(true);
      onControllerReady?.(null);
      return;
    }
    ctrlRef.current = ctrl;
    onControllerReady?.(ctrl);
    return () => {
      ctrlRef.current = null;
      onControllerReady?.(null);
      ctrl.destroy();
    };
  }, []);

  useEffect(() => {
    ctrlRef.current?.setState(state);
  }, [state]);

  useEffect(() => {
    ctrlRef.current?.setAudioLevel(audioLevel ?? null);
  }, [audioLevel]);

  useEffect(() => {
    ctrlRef.current?.setQuality(quality);
  }, [quality]);

  useEffect(() => {
    ctrlRef.current?.setFpsCap(fpsCap);
  }, [fpsCap]);

  if (failed) {
    return (
      <div className={`mc-fallback ${className ?? ""}`}>
        This browser cannot show WebGL 2, so the particle agent is off.
      </div>
    );
  }

  return (
    <canvas
      ref={canvasRef}
      className={className}
      style={style}
      role="img"
      aria-label={`Minecraft particle agent, state: ${state}`}
    />
  );
}
