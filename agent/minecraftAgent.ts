// Realistic shader-lit Minecraft cave 404 scene with:
// - Window movement inertia/slosh & pendulum physics (lanterns + water + particles)
// - Ultra-realistic translucent shader water with caustics, depth color, & swinging reflections
// - Authentic Minecraft stone & deepslate ores
// - Single-loop FPS cap (30/45/60), background tab pause, auto-settling physics, & adaptive quality

import * as THREE from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import {
  createBlockTextures,
  createCrackTexture,
  createGlowTexture,
  createPlayerTextures,
  createSunTexture,
  mulberry32,
} from "./textures";

export type AgentState =
  | "idle"
  | "listening"
  | "thinking"
  | "voice"
  | "research"
  | "review"
  | "analyse"
  | "reading"
  | "speaking"
  | "streaming"
  | "error"
  | "asleep"
  | "mining";

export const AGENT_STATES: readonly AgentState[] = [
  "idle",
  "listening",
  "thinking",
  "voice",
  "research",
  "review",
  "analyse",
  "reading",
  "speaking",
  "streaming",
  "error",
  "asleep",
  "mining",
];

export type QualityPreset = "low" | "balanced" | "high" | "ultra";
export type FpsCap = 30 | 45 | 60;

export type PerformanceMetrics = {
  fps: number;
  frameMs: number;
  quality: QualityPreset;
  fpsCap: FpsCap;
  settled: boolean;
};

export type AgentController = {
  setState(state: AgentState): void;
  setAudioLevel(level: number | null): void;
  setQuality(quality: QualityPreset | "auto"): void;
  setFpsCap(fps: FpsCap): void;
  applyImpulse(ix: number, iy: number): void;
  getMetrics(): PerformanceMetrics;
  destroy(): void;
};

export type AgentOptions = {
  state?: AgentState;
  audioLevel?: number | null;
  quality?: QualityPreset | "auto";
  fpsCap?: FpsCap;
};

const FLOOR = -3.0;
const CEIL = 4.2;
const PLATFORM_TOP = -1.85;

// ---- Shaders ----

const WATER_VERT = /* glsl */ `
uniform float uTime;
uniform float uSloshX;
uniform float uSloshZ;
uniform float uSloshEnergy;
uniform float uBounce;
uniform float uWetness;
uniform vec4 uRipples[4];
varying vec3 vWorld;

float wHeight(vec2 p, float t) {
  float idle = 0.024 * sin(p.x * 2.1 + t * 1.35)
             + 0.020 * sin(p.y * 2.7 - t * 1.18)
             + 0.012 * sin((p.x - p.y) * 4.2 + t * 1.85);
  // Physical slosh tilt + slow traveling roll wave from window inertia
  float tilt = clamp(p.x * uSloshX * 0.11 + p.y * uSloshZ * 0.065, -0.32, 0.32);
  float sloshWave = uSloshEnergy * 0.085 * sin(p.x * 1.15 - uSloshX * 1.9 + t * 2.6);
  float bounceWave = uBounce * 0.055 * cos(length(p - vec2(-1.5, 0.8)) * 1.75 - t * 3.8);

  float rip = 0.0;
  for (int i = 0; i < 4; i++) {
    vec4 r = uRipples[i];
    if (r.w > 0.001) {
      float d = length(p - r.xy);
      float env = exp(-d * 0.72) * exp(-r.z * 1.35) * r.w * uWetness;
      rip += env * 0.052 * sin(d * 7.5 - r.z * 12.5);
    }
  }
  return idle + tilt + sloshWave + bounceWave + rip;
}

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  wp.y += wHeight(wp.xz, uTime);
  vWorld = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const WATER_FRAG = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec3 uCam;
uniform float uSloshX;
uniform float uSloshEnergy;
uniform float uWetness;
uniform vec2 uPointerWake;
uniform vec4 uRipples[4];
uniform vec3 uLanternPos[4];
varying vec3 vWorld;

float band(float x, float c, float w) {
  float d = (x - c) / w;
  return exp(-d * d);
}
float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float fbm(vec2 p) {
  return 0.55 * noise(p) + 0.3 * noise(p * 2.1 + 3.7) + 0.15 * noise(p * 4.3 - 1.9);
}
float wHeight(vec2 p, float t) {
  float base = 0.024 * sin(p.x * 2.1 + t * 1.35)
             + 0.020 * sin(p.y * 2.7 - t * 1.18)
             + 0.012 * sin((p.x - p.y) * 4.2 + t * 1.85)
             + 0.010 * fbm(p * 3.4 + vec2(t * 0.38, -t * 0.28));
  float slosh = uSloshEnergy * 0.068 * sin(p.x * 1.2 - uSloshX * 1.9 + t * 2.6);
  float rip = 0.0;
  for (int i = 0; i < 4; i++) {
    vec4 r = uRipples[i];
    if (r.w > 0.001) {
      float d = length(p - r.xy);
      float env = exp(-d * 0.72) * exp(-r.z * 1.35) * r.w * uWetness;
      rip += env * 0.048 * sin(d * 7.5 - r.z * 12.5);
    }
  }
  return base + slosh + rip;
}
float shimmer(float z, float t, float k) {
  return 0.52 + 0.48 * sin(z * 6.0 + t * 2.4 + k * 1.9);
}
float caustic(vec2 p, float t) {
  vec2 uv1 = p * 1.9 + vec2(t * 0.2, -t * 0.15);
  vec2 uv2 = p * 2.3 - vec2(t * 0.17, t * 0.22);
  float c1 = abs(sin(uv1.x * 2.4 + noise(uv1 * 2.0) * 2.4));
  float c2 = abs(cos(uv2.y * 2.4 + noise(uv2 * 2.0) * 2.4));
  return pow(max(0.0, 1.0 - min(c1, c2)), 3.2);
}

void main() {
  vec2 p = vWorld.xz;
  float t = uTime;
  float e = 0.085;
  float hx = wHeight(p + vec2(e, 0.0), t) - wHeight(p - vec2(e, 0.0), t);
  float hz = wHeight(p + vec2(0.0, e), t) - wHeight(p - vec2(0.0, e), t);
  vec3 n = normalize(vec3(-hx / (2.0 * e) * (1.85 + uSloshEnergy * 0.9), 1.0, -hz / (2.0 * e) * (1.85 + uSloshEnergy * 0.9)));
  vec3 v = normalize(uCam - vWorld);
  float fres = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.1);
  float wob = sin(p.y * 3.8 + t * 1.8) * 0.18 + (fbm(p * 2.4 + vec2(t * 0.28, -t * 0.2)) - 0.5) * (0.62 + uSloshEnergy * 0.55);

  // Depth-based water coloring (lighter aqua near right ledge & left bank, deep dark teal in basin)
  float shallowR = smoothstep(3.2, 0.4, abs(p.x - 2.35) + max(0.0, p.y - 0.5) * 0.35);
  float shallowL = smoothstep(2.6, 0.2, length(p - vec2(-5.4, 1.9)));
  float shallow = clamp(max(shallowR, shallowL), 0.0, 1.0);

  vec3 deepC = vec3(0.008, 0.022, 0.038);
  vec3 shallowC = vec3(0.024, 0.095, 0.122);
  float wave = sin(p.x * 3.1 + p.y * 2.2 + t * 1.4) * 0.5 + 0.5;
  vec3 col = mix(deepC, shallowC, clamp(shallow * 0.72 + wave * 0.12 + fres * 0.38, 0.0, 1.0));

  // Soft shoreline foam & ambient rock-water blend to eliminate dark edges
  float shoreR = smoothstep(2.15, 2.65, p.x) * smoothstep(-1.5, 1.5, p.y);
  col += vec3(0.055, 0.14, 0.17) * shoreR * 0.65;

  // Underwater animated caustics
  float caust = caustic(p + n.xz * 0.35, t);
  col += vec3(0.045, 0.16, 0.2) * caust * (0.28 + shallow * 0.65);

  // Dynamic swinging lantern reflections
  float l0 = band(p.x, uLanternPos[0].x + wob * 0.36, 0.3) * shimmer(p.y, t, 0.0);
  float l1 = band(p.x, uLanternPos[1].x + wob * 0.4, 0.34) * shimmer(p.y, t, 1.3);
  float l2 = band(p.x, uLanternPos[2].x + wob * 0.4, 0.35) * shimmer(p.y, t, 2.7);
  float l3 = band(p.x, uLanternPos[3].x + wob * 0.36, 0.3) * shimmer(p.y, t, 4.1);
  col += vec3(0.22, 0.88, 1.15) * l0 * 0.42 * (0.35 + fres);
  col += vec3(1.18, 0.58, 0.16) * (l1 + l2 + l3 * 0.7) * 0.44 * (0.35 + fres);

  // Glow berry golden reflections
  float gb1 = band(p.x, -3.5 + wob * 0.35, 0.2) * shimmer(p.y, t, 5.2);
  float gb2 = band(p.x, -0.5 + wob * 0.35, 0.2) * shimmer(p.y, t, 6.4);
  col += vec3(0.95, 0.68, 0.22) * (gb1 + gb2) * 0.22 * (0.35 + fres);

  // Vivid purple amethyst cove reflection
  float ameth = band(p.x, -3.6 + wob * 0.55, 1.3) * smoothstep(4.5, -4.5, p.y);
  col += vec3(0.68, 0.18, 1.1) * ameth * (0.34 + fres * 0.65) * (0.78 + 0.22 * shimmer(p.y, t, 3.0));

  // Waterfall plunge foam, frothy ripples & cyan-white reflection
  float fallX = band(p.x, -5.0 + wob * 0.45, 0.72);
  float fallDist = length(p - vec2(-5.0, -3.55));
  float fallFoam = exp(-pow(fallDist / 1.05, 2.0)) * (0.72 + 0.28 * fbm(p * 4.5 - vec2(0.0, t * 2.2)));
  float plungeRipple = exp(-fallDist * 0.55) * (0.5 + 0.5 * sin(fallDist * 6.5 - t * 5.2));
  col += vec3(0.68, 0.9, 1.12) * fallFoam * (0.82 + uSloshEnergy * 0.25);
  col += vec3(0.32, 0.62, 0.88) * (fallX * (0.55 + 0.45 * sin(p.y * 9.0 - t * 6.5)) * 0.32 + plungeRipple * 0.16) * (0.4 + fres);

  // Interactive mouse wake + multi-ripple highlights (smoothly dries after inactivity)
  float wakeDist = length(p - uPointerWake);
  float wakeGlow = exp(-wakeDist * 0.85) * 0.18 * uWetness;
  col += vec3(0.25, 0.58, 0.72) * wakeGlow;

  float rWave = 0.0;
  for (int i = 0; i < 4; i++) {
    vec4 r = uRipples[i];
    if (r.w > 0.001) {
      float rd = length(p - r.xy);
      rWave += exp(-rd * 0.72) * exp(-r.z * 1.4) * r.w * uWetness * max(0.0, sin(rd * 7.5 - r.z * 12.5));
    }
  }
  col += vec3(0.45, 0.78, 0.94) * rWave * 0.42;

  // Sunlit cave opening sky sheen
  col += vec3(0.12, 0.16, 0.22) * fres * smoothstep(3.0, -6.0, p.x);

  // Fine water glints
  float sp = pow(max(0.0, noise(p * 11.0 + vec2(-t * 0.4, t * 0.3))), 18.0) * (1.4 + uSloshEnergy * 1.1);
  col += vec3(0.7, 0.85, 1.0) * sp * (0.25 + fres);

  float alpha = mix(0.78, 0.97, fres + (1.0 - shallow) * 0.14) + fallFoam * 0.08;
  gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
}
`;

const FALL_VERT = /* glsl */ `
uniform float uTime;
varying vec2 vUv;
varying float vCurve;
void main() {
  vUv = uv;
  vec3 pos = position;
  float y = 1.0 - uv.y; // 0 = top lip, 1 = bottom plunge
  // Parabolic forward water arc over the rock lip + subtle organic surface ripple
  float arc = pow(y, 1.45) * 0.42;
  float ripple = 0.028 * sin(y * 12.0 - uTime * 5.2 + uv.x * 8.0);
  pos.z += arc + ripple;
  vCurve = y;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
}
`;

const FALL_FRAG = /* glsl */ `
precision highp float;
uniform float uTime;
uniform float uSpeed;
uniform float uDepthLayer;
varying vec2 vUv;
varying float vCurve;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float fbm(vec2 p) {
  return 0.55 * noise(p) + 0.3 * noise(p * 2.05 + 4.1) + 0.15 * noise(p * 4.2 - 1.7);
}

void main() {
  vec2 uv = vUv;
  float y = 1.0 - uv.y;

  // Multi-scale vertical aerated water streams with organic lateral sway
  float sway = sin(y * 5.0 - uTime * 2.4 + uv.x * 4.0) * 0.035;
  float s1 = fbm(vec2((uv.x + sway) * 9.5, y * 4.2 - uTime * uSpeed * 0.68));
  float s2 = fbm(vec2((uv.x - sway * 0.6) * 20.0 + 2.7, y * 8.8 - uTime * uSpeed * 1.05));
  float streams = smoothstep(0.26, 0.84, s1 * 0.6 + s2 * 0.4);

  // Cresting whitewater foam at top lip & dense aerated splash foam at base
  float lipFoam = smoothstep(0.24, 0.0, y) * (0.55 + 0.45 * s2);
  float baseFoam = smoothstep(0.62, 1.0, y) * (0.65 + 0.35 * s1);
  float mistBreak = smoothstep(0.18, 0.85, s2) * 0.25;

  // Organic feathered side edges (no straight vertical cut lines)
  float edgeNoise = (s1 - 0.5) * 0.16;
  float edge = smoothstep(0.02, 0.22, uv.x + edgeNoise) * smoothstep(0.98, 0.78, uv.x + edgeNoise);
  float vFade = smoothstep(0.0, 0.05, y) * smoothstep(1.0, 0.9, y);

  // Sunlit top-left rim light + deep cool aquatic body
  vec3 deepWater = vec3(0.16, 0.44, 0.70);
  vec3 sunlitWater = vec3(0.45, 0.76, 0.96);
  vec3 foamColor = vec3(0.95, 1.02, 1.12);

  float sunMask = smoothstep(0.85, 0.15, uv.x) * smoothstep(0.9, 0.1, y);
  vec3 waterCol = mix(deepWater, sunlitWater, sunMask * 0.65 + streams * 0.35);
  float foamAmt = clamp(streams * 0.62 + lipFoam * 0.72 + baseFoam * 0.82 + mistBreak, 0.0, 1.0);
  vec3 colr = mix(waterCol, foamColor, foamAmt);

  float alpha = (0.36 + 0.48 * streams + lipFoam * 0.3 + baseFoam * 0.28) * edge * vFade * uDepthLayer;
  gl_FragColor = vec4(colr, clamp(alpha, 0.0, 0.92));
}
`;

const GODRAY_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const GODRAY_FRAG = /* glsl */ `
precision highp float;
uniform float uTime;
uniform float uSeed;
varying vec2 vUv;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
void main() {
  float across = smoothstep(0.0, 0.28, vUv.x) * smoothstep(1.0, 0.72, vUv.x);
  float vertical = smoothstep(0.0, 0.65, vUv.y) * smoothstep(1.0, 0.84, vUv.y);
  float shafts = 0.55 + 0.45 * sin(vUv.x * 18.0 + uSeed * 4.0 + sin(uTime * 0.35 + vUv.y * 2.0));
  float mist = 0.65 + 0.35 * noise(vec2(vUv.x * 5.0 + uTime * 0.12, vUv.y * 3.0 - uTime * 0.18));
  float intensity = pow(max(0.0, across), 1.5) * vertical * shafts * mist * 0.18;
  vec3 col = mix(vec3(1.0, 0.94, 0.78), vec3(1.22, 1.15, 0.96), vUv.y);
  gl_FragColor = vec4(col * intensity, intensity);
}
`;

// ---- Scene ----

type Cell = {
  x: number;
  y: number;
  z: number;
  ry?: number;
  rx?: number;
  rz?: number;
  sx?: number;
  sy?: number;
  sz?: number;
  s?: number;
};

type LanternKind = "soul" | "normal" | "copper";

type LanternRig = {
  pivot: THREE.Group;
  body: THREE.Group;
  light: THREE.PointLight;
  anchor: THREE.Vector3;
  chainLen: number;
  omega: number;
  angleX: number;
  angleZ: number;
  velX: number;
  velZ: number;
  baseIntensity: number;
  phase: number;
};

export function createMinecraftAgent(canvas: HTMLCanvasElement, options: AgentOptions = {}): AgentController | null {
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: "high-performance",
    });
  } catch {
    return null;
  }

  renderer.setClearColor(0x020305, 1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x020305);
  scene.fog = new THREE.FogExp2(0x04070c, 0.022);

  const camera = new THREE.PerspectiveCamera(46, 16 / 9, 0.1, 90);
  const CAM_POS = new THREE.Vector3(0.35, 0.34, 9.05);
  const CAM_LOOK = new THREE.Vector3(0.35, 0.1, -4.5);
  camera.position.copy(CAM_POS);
  camera.lookAt(CAM_LOOK);

  // Post-processing HDR composer
  const initW = canvas.clientWidth || window.innerWidth || 1280;
  const initH = canvas.clientHeight || window.innerHeight || 720;
  const rt = new THREE.WebGLRenderTarget(initW, initH, {
    type: THREE.HalfFloatType,
    samples: 4,
  });
  const composer = new EffectComposer(renderer, rt);
  const renderPass = new RenderPass(scene, camera);
  const bloomPass = new UnrealBloomPass(new THREE.Vector2(initW, initH), 0.24, 0.42, 0.96);
  const outputPass = new OutputPass();
  composer.addPass(renderPass);
  composer.addPass(bloomPass);
  composer.addPass(outputPass);

  const bt = createBlockTextures();
  const pt = createPlayerTextures();
  const glowTex = createGlowTexture();
  const crackTex = createCrackTexture();
  const sunTex = createSunTexture();
  const rnd = mulberry32(1337);

  // ---- Block placement (multi-depth cave relief) ----
  const blk = new Map<string, Cell[]>();
  const put = (key: string, x: number, y: number, z: number, extra: Partial<Cell> = {}) => {
    const a = blk.get(key);
    if (a) a.push({ x, y, z, ...extra });
    else blk.set(key, [{ x, y, z, ...extra }]);
  };
  const weighted = (pairs: [string, number][]): string => {
    let total = 0;
    for (const [, w] of pairs) total += w;
    let r = rnd() * total;
    for (const [k, w] of pairs) {
      r -= w;
      if (r <= 0) return k;
    }
    return pairs[pairs.length - 1][0];
  };
  const variant = (base: string, n: number) => `${base}${Math.floor(rnd() * n)}`;

  // Authentic Minecraft Stone & Deepslate Ore placement
  const ORE_MAP: [string, number, number, number][] = [
    ["gold", -3.5, 1.5, -5.0],
    ["gold_deep", -2.5, 0.5, -4.5],
    ["coal", -2.5, 1.5, -4.6],
    ["copper", -1.5, 1.5, -4.9],
    ["redstone", -1.5, -0.5, -4.7],
    ["redstone", -0.5, -0.5, -5.1],
    ["coal", 0.5, 0.5, -4.9],
    ["gold", 1.5, 1.5, -4.7],
    ["diamond", 1.5, -1.5, -4.6],
    ["diamond", 2.5, 0.5, -4.5],
    ["emerald_deep", 3.5, 1.5, -4.8],
    ["emerald", 4.5, 2.5, -4.9],
    ["iron", 3.5, -0.5, -4.7],
    ["lapis", -0.5, 2.5, -5.2],
  ];
  const oreAt = new Map<string, { name: string; z: number }>();
  for (const [name, x, y, z] of ORE_MAP) oreAt.set(`${x},${y}`, { name, z });

  const GEODE: [string, number, number, number][] = [
    ["amethyst0", -4.5, -2.5, -5.3],
    ["calcite0", -4.5, -1.5, -5.3],
    ["amethyst0", -3.5, -2.5, -5.0],
    ["amethyst0", -3.5, -1.5, -5.1],
    ["calcite0", -3.5, -0.5, -5.2],
    ["amethyst0", -2.5, -2.5, -4.9],
    ["amethyst0", -2.5, -1.5, -5.0],
    ["calcite0", -2.5, -0.5, -5.1],
    ["amethyst0", -1.5, -2.5, -5.2],
    ["calcite0", -1.5, -1.5, -5.3],
  ];
  const geodeAt = new Map<string, { key: string; z: number }>();
  for (const [k, x, y, z] of GEODE) geodeAt.set(`${x},${y}`, { key: k, z });

  const colDepth = (cx: number, cy: number): number => {
    if (cx <= -4.5 && cy >= 1.5) return -6.5;
    if (cx >= -6.5 && cx <= -4.5) return -5.6;
    if (Math.abs(cx - 2.5) < 0.6 && cy >= -1.5 && cy <= 2.5) return -4.4;
    if (Math.abs(cx - -0.5) < 0.6 && cy >= -0.5 && cy <= 2.5) return -4.7;
    if (Math.abs(cx - 4.5) < 0.6 && cy >= -1.5) return -4.8;
    return -5.5 + (rnd() < 0.28 ? 0.5 : 0);
  };

  for (let cx = -10.5; cx <= 5.5; cx += 1) {
    for (let cy = -2.5; cy <= 4.5; cy += 1) {
      if (cx >= -7.5 && cx <= -4.5 && cy >= 2.2) continue;

      const ore = oreAt.get(`${cx},${cy}`);
      if (ore) {
        put(`ore:${ore.name}`, cx, cy, ore.z);
        continue;
      }
      const geo = geodeAt.get(`${cx},${cy}`);
      if (geo) {
        put(geo.key, cx, cy, geo.z);
        continue;
      }

      // Natural bedrock formation behind the waterfall & deep cavern niches
      const isWaterfallWall = cx >= -6.5 && cx <= -3.5 && cy <= 2.5;
      const t = isWaterfallWall
        ? weighted([["bedrock", 52], ["deep", 28], ["mossSide", 14], ["stone", 6]])
        : weighted([
            ["stone", 28],
            ["deep", 26],
            ["tuff", 14],
            ["mossSide", 14],
            ["drip", 7],
            ["calcite", 4],
            ["moss", 5],
            ["bedrock", 2],
          ]);
      const key =
        t === "bedrock" ? variant("bedrock", 2) :
        t === "stone" ? variant("stone", 3) :
        t === "deep" ? variant("deep", 3) :
        t === "tuff" ? variant("tuff", 2) :
        t === "mossSide" ? variant("mossSide", 2) :
        t === "moss" ? variant("moss", 3) :
        t === "drip" ? "drip0" : "calcite0";

      const z = colDepth(cx, cy);
      put(key, cx, cy, z);
      if (z > -5.5) put(variant("deep", 3), cx, cy, -5.5);
    }
  }

  const FALL_SHELVES: [string, number, number, number, number?][] = [
    ["bedrock0", -5.5, 0.45, -5.25, 0.9],
    ["bedrock1", -4.5, 0.45, -5.25, 0.9],
    ["mossSide1", -5.5, -1.5, -4.45, 0.9],
    ["bedrock0", -4.5, -1.5, -4.45, 0.9],
    ["moss0", -6.5, -2.55, -3.7, 0.9],
    ["bedrock1", -3.5, -2.6, -4.2, 0.85],
  ];
  for (const [k, x, y, z, sy] of FALL_SHELVES) {
    put(k, x, y, z, sy ? { sy } : {});
  }

  for (let cx = -10.5; cx <= 5.5; cx += 1) {
    for (let cz = -5.5; cz <= 7.5; cz += 1) {
      if (cx >= 2.5 && cz >= 0.5) {
        const h = cx >= 3.5 || cz >= 1.5 ? 1.15 : 0.72;
        const t = weighted([["moss", 46], ["stone", 30], ["mossSide", 16], ["gravel", 8]]);
        const key =
          t === "moss" ? variant("moss", 3) :
          t === "stone" ? variant("stone", 3) :
          t === "mossSide" ? variant("mossSide", 2) : "gravel0";
        put(key, cx, FLOOR + h / 2, cz, { sy: h });
      } else {
        const t = weighted([["deep", 36], ["moss", 30], ["gravel", 20], ["stone", 14]]);
        const key =
          t === "moss" ? variant("moss", 3) :
          t === "stone" ? variant("stone", 3) :
          t === "deep" ? variant("deep", 3) : "gravel0";
        put(key, cx, -3.5, cz);
      }
    }
  }

  const BANKS: [string, number, number, number, Partial<Cell>][] = [
    ["mossSide0", -6.5, -2.65, 1.5, { sy: 0.7 }],
    ["moss0", -5.8, -2.72, 2.5, { sy: 0.56 }],
    ["stone1", -4.8, -2.78, 2.1, { sy: 0.44 }],
    ["mossSide1", -1.6, -2.72, 0.2, { sy: 0.56 }],
    ["stone2", -0.6, -2.76, -0.4, { sy: 0.48 }],
    ["moss0", 1.5, -2.68, -0.8, { sy: 0.64 }],
    ["mossSide0", 2.4, -2.55, -0.5, { sy: 0.9 }],
    ["stone0", 1.9, -2.74, 1.8, { sy: 0.52 }],
    ["mossSide1", 2.6, -2.58, 2.6, { sy: 0.84 }],
    ["moss0", 3.5, -2.52, -1.6, { sy: 0.96 }],
    ["deep1", 4.5, -2.48, -2.5, { sy: 1.04 }],
    ["mossSide0", 4.5, -2.52, -0.4, { sy: 0.96 }],
  ];
  for (const [k, x, y, z, extra] of BANKS) put(k, x, y, z, extra);

  for (let cx = -10.5; cx <= 5.5; cx += 1) {
    for (let cz = -5.5; cz <= 7.5; cz += 1) {
      if (cx >= -7.8 && cx <= -4.2 && cz <= -2.2) continue;

      const t = weighted([["deep", 42], ["basalt", 20], ["stone", 20], ["tuff", 18]]);
      const key =
        t === "deep" ? variant("deep", 3) :
        t === "stone" ? variant("stone", 3) :
        t === "tuff" ? variant("tuff", 2) : "basalt0";

      const drop =
        cz >= -1.5 && cz <= 2.5 && cx >= -2.5 && cx <= 3.5 && rnd() < 0.45
          ? 0.55
          : rnd() < 0.25
            ? 0.4
            : 0;
      put(key, cx, 4.7 - drop * 0.5, cz, drop ? { sy: 1 + drop } : {});
    }
  }

  const drips: [number, number, number][] = [
    [-3.2, -2.8, 0.9],
    [-1.4, -1.2, 1.25],
    [1.4, -3.4, 0.85],
    [2.9, -0.9, 1.0],
    [-2.8, 1.2, 0.75],
    [4.6, -2.4, 1.15],
    [4.8, 0.6, 0.85],
  ];
  for (const [x, z, len] of drips) {
    put(variant("deep", 3), x, CEIL - len / 2, z, { sy: len });
  }

  for (let cz = -5.5; cz <= 7.5; cz += 1) {
    for (let cy = -3.5; cy <= 4.5; cy += 1) {
      put(variant("bedrock", 2), 5.38, cy, cz);
      const protrude = ((Math.abs(Math.round(cz * 3 + cy * 5)) % 5) === 0) || (cy === -0.5 && cz >= 1.5 && cz <= 3.5);
      if (protrude) {
        put(variant("bedrock", 2), 4.86, cy, cz, { sx: 0.52 });
      }
    }
  }

  // ---- PBR Materials ----
  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const stdMat = (
    map: THREE.Texture,
    bumpMap?: THREE.Texture,
    opts: Partial<THREE.MeshStandardMaterialParameters> = {},
  ) =>
    new THREE.MeshStandardMaterial({
      map,
      bumpMap,
      bumpScale: 0.045,
      roughness: 0.88,
      metalness: 0.04,
      ...opts,
    });

  const matCache = new Map<string, THREE.MeshStandardMaterial>();
  const getMat = (key: string) => {
    let m = matCache.get(key);
    if (!m) {
      const isCrystal = key.startsWith("amethyst") || key.startsWith("crystal");
      const isBedrock = key.startsWith("bedrock");
      m = stdMat(bt.maps[key], bt.bumps[key], {
        color: isBedrock ? 0xd8dde6 : 0xffffff,
        roughness: isCrystal ? 0.28 : isBedrock ? 0.66 : 0.86,
        metalness: isBedrock ? 0.14 : isCrystal ? 0.08 : 0.04,
        bumpScale: isBedrock ? 0.095 : 0.045,
      });
      matCache.set(key, m);
    }
    return m;
  };

  const oreGlowMats: THREE.MeshStandardMaterial[] = [];
  const getOreMat = (name: string) => {
    const key = `ore:${name}`;
    let m = matCache.get(key);
    if (!m) {
      const o = bt.ores.find((x) => x.name === name)!;
      m = stdMat(o.map, o.bump, {
        emissive: 0xffffff,
        emissiveMap: o.glow,
        emissiveIntensity: name === "coal" ? 0 : 1.05,
        roughness: 0.58,
        metalness: name.includes("gold") || name === "iron" || name === "copper" ? 0.24 : 0.1,
      });
      matCache.set(key, m);
      if (name !== "coal") oreGlowMats.push(m);
    }
    return m;
  };

  const dummy = new THREE.Object3D();
  const addInstances = (
    geo: THREE.BufferGeometry,
    mat: THREE.Material | THREE.Material[],
    cells: Cell[],
    cast = true,
    recv = true,
  ) => {
    if (!cells.length) return null;
    const mesh = new THREE.InstancedMesh(geo, mat, cells.length);
    cells.forEach((c, i) => {
      dummy.position.set(c.x, c.y, c.z);
      dummy.rotation.set(c.rx ?? 0, c.ry ?? 0, c.rz ?? 0);
      const s = c.s ?? 1;
      dummy.scale.set(c.sx ?? s, c.sy ?? s, c.sz ?? s);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    });
    mesh.instanceMatrix.needsUpdate = true;
    mesh.castShadow = cast;
    mesh.receiveShadow = recv;
    scene.add(mesh);
    return mesh;
  };

  for (const [key, cells] of blk) {
    addInstances(boxGeo, key.startsWith("ore:") ? getOreMat(key.slice(4)) : getMat(key), cells);
  }

  addInstances(boxGeo, getMat("bedrock0"), [
    { x: 2.55, y: PLATFORM_TOP + 0.21, z: 2.05, ry: 0.42, s: 0.42 },
    { x: 2.95, y: PLATFORM_TOP + 0.08, z: 2.5, ry: 1.05, s: 0.16 },
    { x: 3.95, y: PLATFORM_TOP + 0.06, z: 2.5, ry: 0.2, s: 0.13 },
    { x: 4.18, y: PLATFORM_TOP + 0.06, z: 1.75, ry: 0.8, s: 0.12 },
  ]);

  const addGlowSprite = (x: number, y: number, z: number, scale: number, color: number, opacity: number) => {
    const m = new THREE.SpriteMaterial({
      map: glowTex,
      color,
      transparent: true,
      opacity,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const sp = new THREE.Sprite(m);
    sp.position.set(x, y, z);
    sp.scale.setScalar(scale);
    scene.add(sp);
    return sp;
  };

  // ---- Amethyst Geode Crystals ----
  const crystalMat = new THREE.MeshStandardMaterial({
    map: bt.maps.crystal0,
    bumpMap: bt.bumps.crystal0,
    bumpScale: 0.03,
    roughness: 0.22,
    metalness: 0.1,
    emissive: 0x9038ee,
    emissiveMap: bt.maps.crystal0,
    emissiveIntensity: 0.92,
  });
  const crystalCells: Cell[] = [];
  const clusters: [number, number, number][] = [
    [-4.1, -2.05, -4.65],
    [-3.3, -1.45, -4.45],
    [-2.5, -1.95, -4.35],
    [-1.8, -2.15, -4.65],
  ];
  for (const [cx, cy, cz] of clusters) {
    for (let i = 0; i < 8; i++) {
      const len = 0.36 + rnd() * 0.58;
      crystalCells.push({
        x: cx + (rnd() - 0.5) * 0.5,
        y: cy + (rnd() - 0.5) * 0.25 + len * 0.35,
        z: cz + rnd() * 0.22,
        ry: rnd() * 1.5,
        rz: (rnd() - 0.5) * 0.95,
        rx: (rnd() - 0.5) * 0.45,
        sx: 0.1 + rnd() * 0.1,
        sy: len,
        sz: 0.1 + rnd() * 0.1,
      });
    }
  }
  addInstances(boxGeo, crystalMat, crystalCells, true, false);
  addGlowSprite(-3.2, -1.65, -4.1, 3.2, 0xa840ff, 0.24);

  // ---- Hanging Vines & Glow Berries ----
  const leafMat = new THREE.MeshStandardMaterial({ map: pt.leaf, roughness: 0.85 });
  const vineCells: Cell[] = [];
  const berrySpots: [number, number, number][] = [
    [-3.5, 1.4, -4.35],
    [-0.5, 1.15, -4.45],
    [1.6, 0.75, -4.2],
    [3.8, 1.85, -4.35],
  ];
  const strands: [number, number, number, number][] = [
    [-4.1, -3.1, 4.1, 9],
    [-3.4, -1.8, 4.1, 8],
    [-2.7, -3.6, 4.1, 12],
    [-1.9, -2.1, 4.1, 7],
    [-0.9, -3.8, 4.1, 11],
    [-0.1, -2.5, 4.1, 9],
    [0.9, -3.5, 4.1, 8],
    [1.8, -2.4, 4.1, 12],
    [2.8, -3.7, 4.1, 9],
    [3.7, -2.9, 4.1, 10],
    [4.6, -3.9, 4.1, 7],
    [-3.8, -4.2, 4.1, 9],
    [0.5, -4.6, 4.1, 10],
    [2.7, -4.5, 4.1, 9],
  ];
  for (const [x, z, top, n] of strands) {
    for (let i = 0; i < n; i++) {
      const y = top - 0.28 - i * 0.35;
      vineCells.push({
        x: x + (rnd() - 0.5) * 0.16,
        y,
        z: z + (rnd() - 0.5) * 0.12,
        ry: rnd() * 1.5,
        sx: 0.16 + rnd() * 0.12,
        sy: 0.32 + rnd() * 0.08,
        sz: 0.16 + rnd() * 0.12,
      });
      if (i > 2 && i < n - 1 && rnd() < 0.15) {
        berrySpots.push([x + (rnd() - 0.5) * 0.28, y - 0.1, z + 0.16]);
      }
    }
  }
  addInstances(boxGeo, leafMat, vineCells, true, true);

  const berryMat = new THREE.MeshStandardMaterial({
    color: 0xffc842,
    emissive: 0xff9d18,
    emissiveIntensity: 1.05,
    roughness: 0.35,
  });
  const berryCells: Cell[] = [];
  for (const [bx, by, bz] of berrySpots) {
    for (let i = 0; i < 3; i++) {
      berryCells.push({
        x: bx + (rnd() - 0.5) * 0.24,
        y: by + (rnd() - 0.5) * 0.24,
        z: bz + rnd() * 0.1,
        s: 0.08 + rnd() * 0.055,
      });
    }
  }
  addInstances(boxGeo, berryMat, berryCells, false, false);

  // ---- Physically Swinging Hanging Lanterns (Normal, Soul, Copper) ----
  const ironMetalMat = new THREE.MeshStandardMaterial({ color: 0x3b404b, roughness: 0.48, metalness: 0.68 });
  const copperMetalMat = new THREE.MeshStandardMaterial({ color: 0x8a5234, roughness: 0.42, metalness: 0.72 });
  const normalBulbMat = new THREE.MeshStandardMaterial({
    map: bt.maps.lantern0,
    emissive: 0xffa030,
    emissiveMap: bt.maps.lantern0,
    emissiveIntensity: 1.9,
    color: 0xffbc58,
    roughness: 0.3,
  });
  const soulBulbMat = new THREE.MeshStandardMaterial({
    map: bt.maps.soulLantern0,
    emissive: 0x28e4ff,
    emissiveMap: bt.maps.soulLantern0,
    emissiveIntensity: 1.85,
    color: 0x80f4ff,
    roughness: 0.3,
  });
  const copperBulbMat = new THREE.MeshStandardMaterial({
    map: bt.maps.copperLantern0,
    emissive: 0xff9828,
    emissiveMap: bt.maps.copperLantern0,
    emissiveIntensity: 1.85,
    color: 0xffb250,
    roughness: 0.3,
  });

  const LANTERN_SPECS: Array<{ pos: [number, number, number]; kind: LanternKind }> = [
    { pos: [-5.1, 2.35, -1.6], kind: "soul" },
    { pos: [-3.1, 2.15, -2.2], kind: "normal" },
    { pos: [2.25, 2.15, -2.3], kind: "copper" },
    { pos: [3.65, 1.95, -0.4], kind: "normal" },
  ];

  const lanternRigs: LanternRig[] = [];
  const lanternShaderPos: THREE.Vector3[] = [];
  const tmpLanternWorld = new THREE.Vector3();

  for (let idx = 0; idx < LANTERN_SPECS.length; idx++) {
    const { pos: [x, y, z], kind } = LANTERN_SPECS[idx];
    const anchorY = CEIL + 0.15;
    const chainLen = Math.max(0.55, anchorY - (y + 0.36));

    const pivot = new THREE.Group();
    pivot.position.set(x, anchorY, z);
    scene.add(pivot);

    const frameMat = kind === "copper" ? copperMetalMat : ironMetalMat;
    const bMat = kind === "soul" ? soulBulbMat : kind === "copper" ? copperBulbMat : normalBulbMat;
    const lightColor = kind === "soul" ? 0x32e6ff : kind === "copper" ? 0xff9a34 : 0xffa43c;

    // Segmented voxel chain links
    const links = Math.max(2, Math.floor(chainLen / 0.22));
    for (let i = 0; i < links; i++) {
      const ly = -(i + 0.5) * (chainLen / links);
      const alt = i % 2 === 0;
      const link = new THREE.Mesh(boxGeo, frameMat);
      link.position.set(0, ly, 0);
      link.scale.set(alt ? 0.08 : 0.04, (chainLen / links) * 0.92, alt ? 0.04 : 0.08);
      pivot.add(link);
    }

    // Lantern body at bottom of chain
    const body = new THREE.Group();
    body.position.set(0, -(chainLen + 0.34), 0);
    pivot.add(body);

    const topCap = new THREE.Mesh(boxGeo, frameMat);
    topCap.position.set(0, 0.33, 0);
    topCap.scale.set(0.56, 0.1, 0.56);
    topCap.castShadow = true;
    body.add(topCap);

    const topRing = new THREE.Mesh(boxGeo, frameMat);
    topRing.position.set(0, 0.41, 0);
    topRing.scale.set(0.34, 0.09, 0.34);
    body.add(topRing);

    const botCap = new THREE.Mesh(boxGeo, frameMat);
    botCap.position.set(0, -0.33, 0);
    botCap.scale.set(0.52, 0.09, 0.52);
    botCap.castShadow = true;
    body.add(botCap);

    for (const dx of [-0.21, 0.21]) {
      for (const dz of [-0.21, 0.21]) {
        const post = new THREE.Mesh(boxGeo, frameMat);
        post.position.set(dx, 0, dz);
        post.scale.set(0.065, 0.58, 0.065);
        body.add(post);
      }
    }

    const bulb = new THREE.Mesh(boxGeo, bMat);
    bulb.scale.set(0.38, 0.56, 0.38);
    body.add(bulb);

    const glowMat = new THREE.SpriteMaterial({
      map: glowTex,
      color: lightColor,
      transparent: true,
      opacity: 0.36,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const glowSp = new THREE.Sprite(glowMat);
    glowSp.position.set(0, 0, 0.22);
    glowSp.scale.setScalar(2.2);
    body.add(glowSp);

    const pl = new THREE.PointLight(lightColor, 16, 9.2, 2);
    pl.position.set(0, -0.05, 0);
    body.add(pl);

    lanternShaderPos.push(new THREE.Vector3(x, y, z));
    lanternRigs.push({
      pivot,
      body,
      light: pl,
      anchor: new THREE.Vector3(x, anchorY, z),
      chainLen: chainLen + 0.34,
      omega: Math.sqrt(7.5 / (chainLen + 0.34)),
      angleX: 0,
      angleZ: 0,
      velX: 0,
      velZ: 0,
      baseIntensity: kind === "soul" ? 14.5 : 16.0,
      phase: idx * 1.9,
    });
  }

  // ---- Grass, Wildflowers & Bushes ----
  const grassMat = new THREE.MeshStandardMaterial({ color: 0x5ca43a, roughness: 0.88 });
  const pinkMat = new THREE.MeshStandardMaterial({ color: 0xf47fb4, emissive: 0x802a52, emissiveIntensity: 0.4, roughness: 0.65 });
  const whiteMat = new THREE.MeshStandardMaterial({ color: 0xf4f2e0, emissive: 0x5c5c48, emissiveIntensity: 0.25 });
  const bladeCells: Cell[] = [];
  const tufts: [number, number, number][] = [
    [-5.8, -2.44, 2.5],
    [-6.3, -2.3, 1.5],
    [1.6, -2.36, -0.8],
    [2.4, -2.1, -0.5],
    [3.1, PLATFORM_TOP, 0.9],
    [4.4, PLATFORM_TOP, 1.2],
    [4.8, PLATFORM_TOP, 2.9],
    [3.4, PLATFORM_TOP, 3.2],
    [2.9, PLATFORM_TOP, 2.6],
  ];
  for (const [x, by, z] of tufts) {
    const n = 4 + Math.floor(rnd() * 3);
    for (let i = 0; i < n; i++) {
      const h = 0.2 + rnd() * 0.26;
      bladeCells.push({
        x: x + (rnd() - 0.5) * 0.3,
        y: by + h / 2,
        z: z + (rnd() - 0.5) * 0.3,
        ry: rnd() * 3,
        rz: (rnd() - 0.5) * 0.45,
        sx: 0.045,
        sy: h,
        sz: 0.045,
      });
    }
  }
  const flowerPink: [number, number, number][] = [
    [-6.1, -2.3, 1.6],
    [-5.7, -2.44, 2.6],
    [3.05, PLATFORM_TOP, 2.85],
    [4.55, PLATFORM_TOP, 1.35],
  ];
  const flowerWhite: [number, number, number][] = [
    [-5.95, -2.44, 2.3],
    [3.35, PLATFORM_TOP, 1.1],
    [4.7, PLATFORM_TOP, 2.85],
  ];
  const pinkHeads: Cell[] = [];
  const whiteHeads: Cell[] = [];
  for (const [x, by, z] of flowerPink) {
    const h = 0.24 + rnd() * 0.1;
    bladeCells.push({ x, y: by + h / 2, z, sx: 0.045, sy: h, sz: 0.045 });
    pinkHeads.push({ x, y: by + h, z, s: 0.15, ry: rnd() });
  }
  for (const [x, by, z] of flowerWhite) {
    const h = 0.19 + rnd() * 0.08;
    bladeCells.push({ x, y: by + h / 2, z, sx: 0.045, sy: h, sz: 0.045 });
    whiteHeads.push({ x, y: by + h, z, s: 0.12, ry: rnd() });
  }
  addInstances(boxGeo, grassMat, bladeCells, true, false);
  addInstances(boxGeo, pinkMat, pinkHeads, false, false);
  addInstances(boxGeo, whiteMat, whiteHeads, false, false);

  const bushCells: Cell[] = [];
  const bushes: [number, number, number, number][] = [
    [4.7, -1.9, -2.4, 0.42],
    [4.9, PLATFORM_TOP + 0.15, 0.85, 0.28],
    [-5.6, -2.15, 1.4, 0.28],
  ];
  for (const [x, y, z, r] of bushes) {
    for (let i = 0; i < 8; i++) {
      bushCells.push({
        x: x + (rnd() - 0.5) * r * 1.8,
        y: y + (rnd() - 0.5) * r * 1.4 + 0.15,
        z: z + (rnd() - 0.5) * r * 1.6,
        ry: rnd() * 1.5,
        s: 0.19 + rnd() * 0.19,
      });
    }
  }
  addInstances(boxGeo, leafMat, bushCells, true, true);

  // ---- Stepped 3-Tier Curved Cascading Waterfall + Falling Droplets & Mist ----
  const fallMats: THREE.ShaderMaterial[] = [];
  const makeFallTier = (w: number, h: number, x: number, y: number, z: number, rx: number, speed: number) => {
    const geo = new THREE.PlaneGeometry(w, h, 14, 24);
    const matFront = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uSpeed: { value: speed }, uDepthLayer: { value: 1.0 } },
      vertexShader: FALL_VERT,
      fragmentShader: FALL_FRAG,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const front = new THREE.Mesh(geo, matFront);
    front.position.set(x, y, z);
    front.rotation.x = rx;
    front.renderOrder = 3;
    scene.add(front);
    fallMats.push(matFront);

    // Secondary slightly recessed veil for volumetric depth
    const matBack = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uSpeed: { value: speed * 0.84 }, uDepthLayer: { value: 0.52 } },
      vertexShader: FALL_VERT,
      fragmentShader: FALL_FRAG,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const back = new THREE.Mesh(geo, matBack);
    back.position.set(x, y - 0.04, z - 0.14);
    back.rotation.x = rx * 0.85;
    back.renderOrder = 2;
    scene.add(back);
    fallMats.push(matBack);
  };
  makeFallTier(1.38, 2.7, -5.0, 2.15, -5.42, 0.06, 4.0);
  makeFallTier(1.48, 2.45, -5.0, -0.05, -4.62, 0.08, 4.5);
  makeFallTier(1.6, 2.25, -5.0, -1.98, -3.82, 0.1, 5.0);

  // Continuous falling waterfall droplets & plunge spray
  const FALL_DROP_N = 56;
  const fallDropPos = new Float32Array(FALL_DROP_N * 3);
  const fallDrops = Array.from({ length: FALL_DROP_N }, (_, i) => ({
    x: -5.0 + (rnd() - 0.5) * 1.15,
    y: 3.1 - (i / FALL_DROP_N) * 6.0,
    z: -5.2 + rnd() * 1.8,
    vx: (rnd() - 0.5) * 0.35,
    vy: -(2.4 + rnd() * 2.2),
    vz: 0.35 + rnd() * 0.65,
    tier: i % 3,
  }));
  const fallDropGeo = new THREE.BufferGeometry();
  fallDropGeo.setAttribute("position", new THREE.BufferAttribute(fallDropPos, 3));
  const fallDropMat = new THREE.PointsMaterial({
    color: 0xdff4ff,
    size: 0.11,
    map: glowTex,
    transparent: true,
    opacity: 0.78,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const fallDropPoints = new THREE.Points(fallDropGeo, fallDropMat);
  fallDropPoints.frustumCulled = false;
  fallDropPoints.renderOrder = 4;
  scene.add(fallDropPoints);

  const MIST_N = 36;
  const mistPos = new Float32Array(MIST_N * 3);
  const mistData = Array.from({ length: MIST_N }, (_, i) => ({
    x: -5.0 + ((i % 9) - 4) * 0.24 + (rnd() - 0.5) * 0.22,
    y: -2.88 + rnd() * 0.68,
    z: -3.45 + (rnd() - 0.5) * 0.7,
    phase: rnd() * 6.28,
    speed: 0.65 + rnd() * 0.75,
  }));
  const mistGeo = new THREE.BufferGeometry();
  mistGeo.setAttribute("position", new THREE.BufferAttribute(mistPos, 3));
  const mistMat = new THREE.PointsMaterial({
    color: 0xdcf2ff,
    size: 0.48,
    map: glowTex,
    transparent: true,
    opacity: 0.36,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const mistPoints = new THREE.Points(mistGeo, mistMat);
  mistPoints.frustumCulled = false;
  mistPoints.renderOrder = 4;
  scene.add(mistPoints);

  const opening = new THREE.Mesh(
    new THREE.PlaneGeometry(4.0, 3.2),
    new THREE.MeshBasicMaterial({
      map: sunTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      color: 0xfff8e6,
      opacity: 0.82,
    }),
  );
  opening.position.set(-6.0, 3.35, -5.85);
  scene.add(opening);
  addGlowSprite(-5.8, 3.25, -5.1, 6.2, 0xfff3d4, 0.34);
  addGlowSprite(-5.1, 2.85, -4.7, 3.0, 0xfff8e8, 0.26);

  const rayMats: THREE.ShaderMaterial[] = [];
  const rayMeshes: THREE.Mesh[] = [];
  const RAY_SPECS: [number, number, number, number, number, number, number][] = [
    [-4.3, 1.5, -4.3, 3.2, 7.2, -0.56, 0.3],
    [-3.7, 1.2, -3.6, 2.6, 7.5, -0.62, 1.4],
    [-4.8, 1.0, -3.1, 2.4, 6.8, -0.48, 2.5],
    [-3.1, 1.4, -4.8, 2.8, 7.4, -0.58, 3.7],
  ];
  for (const [x, y, z, w, h, rz, seed] of RAY_SPECS) {
    const rMat = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uSeed: { value: seed } },
      vertexShader: GODRAY_VERT,
      fragmentShader: GODRAY_FRAG,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    const ray = new THREE.Mesh(new THREE.PlaneGeometry(w, h), rMat);
    ray.position.set(x, y, z);
    ray.rotation.z = rz;
    ray.rotation.y = 0.2;
    ray.renderOrder = 4;
    scene.add(ray);
    rayMats.push(rMat);
    rayMeshes.push(ray);
  }

  const sunnyLeafMat = new THREE.MeshStandardMaterial({
    map: pt.leaf,
    color: 0xdff4a8,
    emissive: 0x729634,
    emissiveIntensity: 0.72,
    roughness: 0.85,
  });
  const sunnyCells: Cell[] = [];
  const sunnySpots: [number, number, number][] = [
    [-6.6, 3.6, -4.5], [-5.8, 3.9, -4.4], [-4.8, 3.7, -4.5], [-6.1, 2.9, -4.5],
    [-7.0, 2.8, -4.6], [-4.3, 3.4, -4.6], [-5.2, 3.25, -4.2], [-4.1, 3.85, -3.8],
  ];
  for (const [x, y, z] of sunnySpots) {
    sunnyCells.push({ x, y, z, ry: rnd() * 1.5, s: 0.34 + rnd() * 0.34 });
  }
  addInstances(boxGeo, sunnyLeafMat, sunnyCells, false, false);

  const ripples = [
    new THREE.Vector4(0, 0, 10, 0),
    new THREE.Vector4(0, 0, 10, 0),
    new THREE.Vector4(0, 0, 10, 0),
    new THREE.Vector4(0, 0, 10, 0),
  ];
  let rippleIdx = 0;

  // ---- Interactive Shader Lake Water ----
  const waterMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uCam: { value: new THREE.Vector3() },
      uSloshX: { value: 0 },
      uSloshZ: { value: 0 },
      uSloshEnergy: { value: 0 },
      uBounce: { value: 0 },
      uWetness: { value: 1 },
      uPointerWake: { value: new THREE.Vector2(-2.0, 1.0) },
      uRipples: { value: ripples },
      uLanternPos: { value: lanternShaderPos },
    },
    vertexShader: WATER_VERT,
    fragmentShader: WATER_FRAG,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const lake = new THREE.Mesh(new THREE.PlaneGeometry(18, 15, 80, 68), waterMat);
  lake.rotation.x = -Math.PI / 2;
  lake.position.set(-2.5, -2.92, 1.5);
  lake.renderOrder = 2;
  scene.add(lake);

  // ---- Water Splash Droplets (triggered on strong slosh or click) ----
  const SPLASH_N = 28;
  const splashPos = new Float32Array(SPLASH_N * 3);
  for (let i = 0; i < SPLASH_N; i++) splashPos[i * 3 + 1] = -100;
  const splashGeo = new THREE.BufferGeometry();
  splashGeo.setAttribute("position", new THREE.BufferAttribute(splashPos, 3));
  const splashMat = new THREE.PointsMaterial({
    color: 0xc2ecff,
    size: 0.14,
    map: glowTex,
    transparent: true,
    opacity: 0.85,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const splashes = new THREE.Points(splashGeo, splashMat);
  splashes.frustumCulled = false;
  scene.add(splashes);
  const splashData = Array.from({ length: SPLASH_N }, () => ({
    p: new THREE.Vector3(0, -100, 0),
    v: new THREE.Vector3(),
    life: 0,
  }));
  const spawnSplashes = (x: number, z: number, count: number) => {
    let made = 0;
    for (const s of splashData) {
      if (s.life > 0) continue;
      if (made >= count) break;
      s.p.set(x + (rnd() - 0.5) * 1.4, -2.85, z + (rnd() - 0.5) * 1.4);
      s.v.set((rnd() - 0.5) * 2.1, 1.1 + rnd() * 1.8, (rnd() - 0.5) * 2.1);
      s.life = 0.4 + rnd() * 0.35;
      made++;
    }
  };
  const updateSplashes = (dt: number) => {
    let any = false;
    for (let i = 0; i < SPLASH_N; i++) {
      const s = splashData[i];
      if (s.life > 0) {
        s.life -= dt;
        s.v.y -= 6.5 * dt;
        s.p.addScaledVector(s.v, dt);
        if (s.life <= 0 || s.p.y < -3.0) {
          s.life = 0;
          s.p.set(0, -100, 0);
        }
        any = true;
      }
      splashPos[i * 3] = s.p.x;
      splashPos[i * 3 + 1] = s.p.y;
      splashPos[i * 3 + 2] = s.p.z;
    }
    if (any) splashGeo.attributes.position.needsUpdate = true;
  };

  // ---- Steve (articulated 3/4 mining stance) ----
  const skinMat = (map: THREE.Texture) =>
    new THREE.MeshStandardMaterial({ map, roughness: 0.82, metalness: 0.02 });
  const faceMat = skinMat(pt.face);
  const hairMat = skinMat(pt.hair);
  const shirtMat = skinMat(pt.shirt);
  const armMat = skinMat(pt.arm);
  const legMat = skinMat(pt.leg);
  const skinSideMat = skinMat(pt.skin);

  const steve = new THREE.Group();
  steve.position.set(3.08, PLATFORM_TOP - 0.02, 2.15);
  steve.rotation.y = Math.PI / 2 - 0.22;
  scene.add(steve);

  const legGeo = new THREE.BoxGeometry(0.25, 0.75, 0.25);
  const leftLegPivot = new THREE.Group();
  leftLegPivot.position.set(0.13, 0.75, 0);
  const leftLeg = new THREE.Mesh(legGeo, legMat);
  leftLeg.position.set(0, -0.375, 0);
  leftLegPivot.add(leftLeg);
  leftLegPivot.rotation.x = 0.25;
  steve.add(leftLegPivot);

  const rightLegPivot = new THREE.Group();
  rightLegPivot.position.set(-0.13, 0.75, 0);
  const rightLeg = new THREE.Mesh(legGeo, legMat);
  rightLeg.position.set(0, -0.375, 0);
  rightLegPivot.add(rightLeg);
  rightLegPivot.rotation.x = -0.28;
  steve.add(rightLegPivot);

  const upperBody = new THREE.Group();
  upperBody.position.set(0, 0.75, 0);
  upperBody.rotation.x = 0.16;
  steve.add(upperBody);

  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.75, 0.25), shirtMat);
  torso.position.set(0, 0.375, 0);
  upperBody.add(torso);

  const headPivot = new THREE.Group();
  headPivot.position.set(0, 0.75, 0);
  const head = new THREE.Mesh(
    new THREE.BoxGeometry(0.5, 0.5, 0.5),
    [hairMat, hairMat, hairMat, skinSideMat, faceMat, hairMat],
  );
  head.position.set(0, 0.25, 0);
  headPivot.add(head);
  headPivot.rotation.x = 0.08;
  headPivot.rotation.y = -0.06;
  upperBody.add(headPivot);

  const armGeo = new THREE.BoxGeometry(0.24, 0.74, 0.24);
  const leftArmPivot = new THREE.Group();
  leftArmPivot.position.set(0.37, 0.68, 0);
  const leftArm = new THREE.Mesh(armGeo, armMat);
  leftArm.position.set(0, -0.31, 0);
  leftArmPivot.add(leftArm);
  upperBody.add(leftArmPivot);

  const rightArmPivot = new THREE.Group();
  rightArmPivot.position.set(-0.37, 0.68, 0);
  const rightArm = new THREE.Mesh(armGeo, armMat);
  rightArm.position.set(0, -0.31, 0);
  rightArmPivot.add(rightArm);
  upperBody.add(rightArmPivot);

  const woodMat = new THREE.MeshStandardMaterial({ color: 0x7c532c, roughness: 0.78 });
  const diamondMat = new THREE.MeshStandardMaterial({
    color: 0x4bf0eb,
    emissive: 0x169aa0,
    emissiveIntensity: 0.72,
    roughness: 0.22,
    metalness: 0.16,
  });
  const diamondEdgeMat = new THREE.MeshStandardMaterial({
    color: 0x1b6d75,
    roughness: 0.35,
    metalness: 0.2,
  });

  const pick = new THREE.Group();
  pick.position.set(0, -0.62, 0.04);
  pick.rotation.x = 2.22;

  const handle = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.74, 0.08), woodMat);
  handle.position.set(0, 0.32, 0);
  pick.add(handle);

  const ferrule = new THREE.Mesh(new THREE.BoxGeometry(0.105, 0.11, 0.13), diamondEdgeMat);
  ferrule.position.set(0, 0.68, 0);
  pick.add(ferrule);

  const pickCenter = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.13, 0.48), diamondMat);
  pickCenter.position.set(0, 0.7, 0);
  pick.add(pickCenter);

  for (const dir of [-1, 1]) {
    const tip1 = new THREE.Mesh(new THREE.BoxGeometry(0.105, 0.13, 0.19), diamondMat);
    tip1.position.set(0, 0.61, dir * 0.28);
    pick.add(tip1);

    const tip2 = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.11, 0.12), diamondMat);
    tip2.position.set(0, 0.51, dir * 0.37);
    pick.add(tip2);
  }
  rightArmPivot.add(pick);

  steve.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });

  // ---- Lighting ----
  scene.add(new THREE.HemisphereLight(0x4b6b8f, 0x222c3a, 0.85));
  scene.add(new THREE.AmbientLight(0x2a3b52, 0.44));

  const sunLight = new THREE.DirectionalLight(0xfff0d0, 1.55);
  sunLight.position.set(-8.5, 8.5, -2.0);
  sunLight.target.position.set(1.5, -2.5, 1.0);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(1024, 1024);
  sunLight.shadow.camera.left = -12;
  sunLight.shadow.camera.right = 12;
  sunLight.shadow.camera.top = 10;
  sunLight.shadow.camera.bottom = -10;
  sunLight.shadow.camera.near = 0.5;
  sunLight.shadow.camera.far = 36;
  sunLight.shadow.bias = -0.0005;
  sunLight.shadow.normalBias = 0.025;
  scene.add(sunLight);
  scene.add(sunLight.target);

  const openingLight = new THREE.PointLight(0xfff0d2, 18, 15, 2);
  openingLight.position.set(-5.3, 3.0, -4.1);
  scene.add(openingLight);

  const amethystLight = new THREE.PointLight(0xb24cff, 16, 8.5, 2);
  amethystLight.position.set(-3.1, -1.5, -3.5);
  scene.add(amethystLight);

  const waterBounce = new THREE.PointLight(0x3baad0, 6.0, 9, 2);
  waterBounce.position.set(-4.6, -1.8, 0.4);
  scene.add(waterBounce);

  const shoreBounce = new THREE.PointLight(0x2c6e8c, 6.5, 9, 2);
  shoreBounce.position.set(1.8, -2.3, 2.2);
  scene.add(shoreBounce);

  const frontFill = new THREE.PointLight(0x7694bc, 5.5, 18, 2);
  frontFill.position.set(1.4, 1.4, 5.2);
  scene.add(frontFill);

  const steveRimLight = new THREE.PointLight(0xffdcb0, 9.5, 7.0, 2);
  steveRimLight.position.set(2.25, 0.9, 3.05);
  scene.add(steveRimLight);

  const impactLight = new THREE.PointLight(0xffc970, 0, 7.0, 2);
  impactLight.position.set(4.3, -0.5, 2.2);
  scene.add(impactLight);

  // ---- Crack decal + impact flash on the bedrock wall ----
  const IMPACT = new THREE.Vector3(4.59, -0.55, 2.22);
  const crackMat = new THREE.MeshBasicMaterial({
    map: crackTex,
    transparent: true,
    depthWrite: false,
    opacity: 0.92,
  });
  const crack = new THREE.Mesh(new THREE.PlaneGeometry(0.95, 0.95), crackMat);
  crack.position.set(IMPACT.x - 0.015, IMPACT.y, IMPACT.z);
  crack.rotation.y = -Math.PI / 2;
  scene.add(crack);
  const impactGlow = addGlowSprite(IMPACT.x - 0.16, IMPACT.y, IMPACT.z, 2.1, 0xffc66e, 0);

  // ---- Break particles (bedrock chips) ----
  const CHIP_N = 36;
  const chipMesh = new THREE.InstancedMesh(boxGeo, getMat("bedrock0"), CHIP_N);
  chipMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  chipMesh.castShadow = false;
  chipMesh.receiveShadow = false;
  chipMesh.frustumCulled = false;
  chipMesh.visible = false;
  scene.add(chipMesh);

  type Chip = { p: THREE.Vector3; v: THREE.Vector3; rot: THREE.Euler; spin: THREE.Vector3; life: number };
  const chips: Chip[] = [];
  for (let i = 0; i < CHIP_N; i++) {
    chips.push({ p: new THREE.Vector3(), v: new THREE.Vector3(), rot: new THREE.Euler(), spin: new THREE.Vector3(), life: 0 });
    dummy.position.set(0, -100, 0);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.setScalar(0.0001);
    dummy.updateMatrix();
    chipMesh.setMatrixAt(i, dummy.matrix);
  }
  chipMesh.instanceMatrix.needsUpdate = true;

  const spawnChips = (count: number) => {
    let made = 0;
    for (const c of chips) {
      if (c.life > 0) continue;
      if (made >= count) break;
      c.p.set(IMPACT.x + (rnd() - 0.5) * 0.12, IMPACT.y + (rnd() - 0.5) * 0.45, IMPACT.z + (rnd() - 0.5) * 0.55);
      c.v.set(-(0.55 + rnd() * 1.45), 0.9 + rnd() * 1.8, (rnd() - 0.5) * 2.1);
      c.rot.set(rnd() * 3, rnd() * 3, rnd() * 3);
      c.spin.set((rnd() - 0.5) * 12, (rnd() - 0.5) * 12, (rnd() - 0.5) * 12);
      c.life = 0.95 + rnd() * 0.55;
      made++;
    }
    chipMesh.visible = true;
  };

  const chipDummy = new THREE.Object3D();
  const updateChips = (dt: number) => {
    if (!chipMesh.visible) return;
    let any = false;
    for (let i = 0; i < CHIP_N; i++) {
      const c = chips[i];
      if (c.life <= 0) continue;
      any = true;
      c.life -= dt;
      if (c.life > 0) {
        c.v.y -= 6.8 * dt;
        c.p.addScaledVector(c.v, dt);
        if (c.p.y < PLATFORM_TOP + 0.05) {
          c.p.y = PLATFORM_TOP + 0.05;
          c.v.set(0, 0, 0);
          c.spin.set(0, 0, 0);
        }
        c.rot.x += c.spin.x * dt;
        c.rot.y += c.spin.y * dt;
        c.rot.z += c.spin.z * dt;
        const s = Math.min(1, c.life * 3) * (0.75 + 0.4 * Math.abs(Math.sin(c.rot.x * 2.0)));
        chipDummy.position.copy(c.p);
        chipDummy.rotation.copy(c.rot);
        chipDummy.scale.setScalar(Math.max(0.001, s * 0.1));
      } else {
        chipDummy.position.set(0, -100, 0);
        chipDummy.rotation.set(0, 0, 0);
        chipDummy.scale.setScalar(0.0001);
      }
      chipDummy.updateMatrix();
      chipMesh.setMatrixAt(i, chipDummy.matrix);
    }
    chipMesh.instanceMatrix.needsUpdate = true;
    if (!any) chipMesh.visible = false;
  };

  // ---- Fiery Impact Sparks ----
  const SPARK_N = 32;
  const sparkPos = new Float32Array(SPARK_N * 3);
  for (let i = 0; i < SPARK_N; i++) sparkPos[i * 3 + 1] = -100;
  const sparkGeo = new THREE.BufferGeometry();
  sparkGeo.setAttribute("position", new THREE.BufferAttribute(sparkPos, 3));
  const sparkMat = new THREE.PointsMaterial({
    color: 0xffc864,
    size: 0.16,
    map: glowTex,
    transparent: true,
    opacity: 1,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const sparks = new THREE.Points(sparkGeo, sparkMat);
  sparks.frustumCulled = false;
  scene.add(sparks);
  const sparkData = Array.from({ length: SPARK_N }, () => ({
    p: new THREE.Vector3(0, -100, 0),
    v: new THREE.Vector3(),
    life: 0,
  }));

  const spawnSparks = () => {
    for (const s of sparkData) {
      s.p.set(IMPACT.x - 0.06 + (rnd() - 0.5) * 0.14, IMPACT.y + (rnd() - 0.5) * 0.25, IMPACT.z + (rnd() - 0.5) * 0.3);
      s.v.set(-(0.8 + rnd() * 2.4), (rnd() - 0.15) * 2.6, (rnd() - 0.5) * 2.5);
      s.life = 0.24 + rnd() * 0.38;
    }
  };
  const updateSparks = (dt: number) => {
    let any = false;
    for (let i = 0; i < SPARK_N; i++) {
      const s = sparkData[i];
      if (s.life > 0) {
        s.life -= dt;
        s.v.y -= 5.2 * dt;
        s.p.addScaledVector(s.v, dt);
        if (s.life <= 0) s.p.set(0, -100, 0);
        any = true;
      }
      sparkPos[i * 3] = s.p.x;
      sparkPos[i * 3 + 1] = s.p.y;
      sparkPos[i * 3 + 2] = s.p.z;
    }
    if (any) sparkGeo.attributes.position.needsUpdate = true;
  };

  // ---- Floating Dust Motes ----
  const DUST_N = 100;
  const dustBase = new Float32Array(DUST_N * 3);
  const dustPhase = new Float32Array(DUST_N);
  const dustPos = new Float32Array(DUST_N * 3);
  const drnd = mulberry32(777);
  for (let i = 0; i < DUST_N; i++) {
    dustBase[i * 3] = -6.8 + drnd() * 12.2;
    dustBase[i * 3 + 1] = -2.5 + drnd() * 6.0;
    dustBase[i * 3 + 2] = -4.6 + drnd() * 10.0;
    dustPhase[i] = drnd() * 20;
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
  const dustMat = new THREE.PointsMaterial({
    color: 0xffe4b8,
    size: 0.06,
    map: glowTex,
    transparent: true,
    opacity: 0.45,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const dust = new THREE.Points(dustGeo, dustMat);
  dust.frustumCulled = false;
  scene.add(dust);
  const updateDust = (t: number) => {
    for (let i = 0; i < DUST_N; i++) {
      const ph = dustPhase[i];
      dustPos[i * 3] = dustBase[i * 3] + Math.sin(t * 0.21 + ph) * 0.35;
      dustPos[i * 3 + 1] = dustBase[i * 3 + 1] + Math.sin(t * 0.33 + ph * 1.7) * 0.3;
      dustPos[i * 3 + 2] = dustBase[i * 3 + 2] + Math.cos(t * 0.17 + ph) * 0.3;
    }
    dustGeo.attributes.position.needsUpdate = true;
  };

  // ---- Window Movement Physics & Interactive Water Ripples ----
  let prevWinX = typeof window !== "undefined" ? window.screenX : 0;
  let prevWinY = typeof window !== "undefined" ? window.screenY : 0;
  let smoothWinVx = 0;
  let smoothWinVy = 0;

  let sloshX = 0;
  let sloshZ = 0;
  let sloshVelX = 0;
  let sloshVelZ = 0;
  let bounceY = 0;
  let bounceVelY = 0;
  let physicsSettled = true;
  let lastSplashAt = -10;
  let lastWaterActivityAt = 0;
  let waterWetness = 0;
  const wakeTarget = new THREE.Vector2(-2.0, 1.0);
  const wakeCur = new THREE.Vector2(-2.0, 1.0);

  const triggerWaterRipple = (wx: number, wz: number, strength = 1.0) => {
    ripples[rippleIdx].set(wx, wz, 0.01, Math.min(1.5, Math.max(0.25, strength)));
    rippleIdx = (rippleIdx + 1) % 4;
    wakeTarget.set(wx, wz);
    lastWaterActivityAt = elapsed;
    physicsSettled = false;
  };

  const injectPhysicsImpulse = (ix: number, iy: number, iz = 0) => {
    const cx = Math.max(-7, Math.min(7, ix));
    const cy = Math.max(-7, Math.min(7, iy));
    const cz = Math.max(-7, Math.min(7, iz));
    // Inertia: moving window left (ix < 0) pushes water & lanterns smoothly right (+X)
    sloshVelX += -cx * 0.24;
    sloshVelZ += -cz * 0.16;
    bounceVelY += cy * 0.2;

    for (let i = 0; i < lanternRigs.length; i++) {
      const L = lanternRigs[i];
      L.velZ += -cx * (0.15 + i * 0.02);
      L.velX += cy * 0.09 - cz * 0.12;
    }
    lastWaterActivityAt = elapsed;
    physicsSettled = false;
  };

  const stepEnvironmentPhysics = (dt: number, t: number) => {
    // 1. Poll browser window position & low-pass filter velocity for buttery-smooth inertia
    if (typeof window !== "undefined") {
      const wx = window.screenX;
      const wy = window.screenY;
      const dx = wx - prevWinX;
      const dy = wy - prevWinY;
      prevWinX = wx;
      prevWinY = wy;

      const rawVx = Math.abs(dx) < 320 ? dx / Math.max(0.008, dt) : 0;
      const rawVy = Math.abs(dy) < 320 ? dy / Math.max(0.008, dt) : 0;
      const alpha = 1 - Math.exp(-dt * 9.5);
      const nextVx = smoothWinVx + (rawVx - smoothWinVx) * alpha;
      const nextVy = smoothWinVy + (rawVy - smoothWinVy) * alpha;
      const dvx = nextVx - smoothWinVx;
      const dvy = nextVy - smoothWinVy;
      smoothWinVx = nextVx;
      smoothWinVy = nextVy;

      if (Math.hypot(smoothWinVx, smoothWinVy) > 8 || Math.hypot(dvx, dvy) > 6) {
        // Continuous smooth force proportional to filtered window velocity & acceleration
        const fx = Math.max(-6, Math.min(6, smoothWinVx * 0.0045 + dvx * 0.0032));
        const fy = Math.max(-6, Math.min(6, smoothWinVy * 0.0045 + dvy * 0.0032));
        sloshVelX += -fx * dt * 8.5;
        bounceVelY += fy * dt * 7.0;
        for (let i = 0; i < lanternRigs.length; i++) {
          const L = lanternRigs[i];
          L.velZ += -fx * dt * (5.2 + i * 0.55);
          L.velX += fy * dt * 3.0;
        }
        lastWaterActivityAt = t;
        physicsSettled = false;

        if (Math.hypot(dx, dy) > 16 && t - lastSplashAt > 0.24) {
          lastSplashAt = t;
          const rx = dx > 0 ? -2.2 : 0.6;
          spawnSplashes(rx, 1.0, 5);
          triggerWaterRipple(rx, 1.1, 0.9);
        }
      }
    }

    // 2. Smoothly advance multi-ripple ring buffer & 3.5-5s inactivity dry-out
    for (let i = 0; i < 4; i++) {
      if (ripples[i].w > 0.001) {
        ripples[i].z += dt;
        if (ripples[i].z > 3.6) ripples[i].w = 0;
      }
    }
    const idleFor = t - lastWaterActivityAt;
    const targetWet = idleFor < 3.2 ? 1.0 : Math.max(0, 1 - (idleFor - 3.2) / 1.6);
    waterWetness += (targetWet - waterWetness) * Math.min(1, dt * (targetWet > waterWetness ? 6.0 : 2.8));
    waterMat.uniforms.uWetness.value = waterWetness;

    wakeCur.lerp(wakeTarget, Math.min(1, dt * 6.5));
    waterMat.uniforms.uPointerWake.value.copy(wakeCur);

    // 3. Slow, weighty water spring-damper slosh & bounce
    if (!physicsSettled) {
      const kWater = 4.2;
      const cWater = 1.35;
      const ax = -kWater * sloshX - cWater * sloshVelX;
      const az = -kWater * sloshZ - cWater * sloshVelZ;
      const ay = -5.5 * bounceY - 1.55 * bounceVelY;

      sloshVelX += ax * dt;
      sloshVelZ += az * dt;
      bounceVelY += ay * dt;
      sloshX = Math.max(-3.0, Math.min(3.0, sloshX + sloshVelX * dt));
      sloshZ = Math.max(-3.0, Math.min(3.0, sloshZ + sloshVelZ * dt));
      bounceY = Math.max(-2.2, Math.min(2.2, bounceY + bounceVelY * dt));

      const energy = Math.min(1.4, Math.hypot(sloshX, sloshVelX * 0.45, bounceY * 0.5));
      waterMat.uniforms.uSloshX.value = sloshX;
      waterMat.uniforms.uSloshZ.value = sloshZ;
      waterMat.uniforms.uSloshEnergy.value = energy;
      waterMat.uniforms.uBounce.value = bounceY;

      // Slow, natural pendulum spring-damper step
      let maxLanternMotion = 0;
      const lanternDamp = 0.55;
      for (let i = 0; i < lanternRigs.length; i++) {
        const L = lanternRigs[i];
        const w2 = L.omega * L.omega;
        const accZ = -w2 * L.angleZ - lanternDamp * L.velZ;
        const accX = -w2 * L.angleX - lanternDamp * L.velX;
        L.velZ += accZ * dt;
        L.velX += accX * dt;
        L.angleZ = Math.max(-0.48, Math.min(0.48, L.angleZ + L.velZ * dt));
        L.angleX = Math.max(-0.48, Math.min(0.48, L.angleX + L.velX * dt));
        maxLanternMotion = Math.max(
          maxLanternMotion,
          Math.abs(L.angleZ),
          Math.abs(L.angleX),
          Math.abs(L.velZ) * 0.25,
          Math.abs(L.velX) * 0.25,
        );
      }

      if (
        energy < 0.0008 &&
        Math.abs(sloshVelX) < 0.001 &&
        Math.abs(bounceVelY) < 0.001 &&
        maxLanternMotion < 0.0008
      ) {
        sloshX = sloshZ = sloshVelX = sloshVelZ = bounceY = bounceVelY = 0;
        for (let i = 0; i < lanternRigs.length; i++) {
          lanternRigs[i].angleX = lanternRigs[i].angleZ = lanternRigs[i].velX = lanternRigs[i].velZ = 0;
        }
        physicsSettled = true;
      }
    } else {
      waterMat.uniforms.uSloshX.value = 0;
      waterMat.uniforms.uSloshZ.value = 0;
      waterMat.uniforms.uSloshEnergy.value = 0;
      waterMat.uniforms.uBounce.value = 0;
    }

    // 4. Gentle continuous cave breeze + subtle float on every lantern (unique timing per lantern)
    for (let i = 0; i < lanternRigs.length; i++) {
      const L = lanternRigs[i];
      const breezeZ = 0.028 * Math.sin(t * 0.62 + L.phase) + 0.014 * Math.sin(t * 1.13 + L.phase * 1.7);
      const breezeX = 0.018 * Math.cos(t * 0.54 + L.phase * 1.3);
      L.pivot.rotation.z = L.angleZ + breezeZ;
      L.pivot.rotation.x = L.angleX + breezeX;
      L.body.position.y = -(L.chainLen) + Math.sin(t * 1.15 + L.phase) * 0.014;

      tmpLanternWorld.set(0, -L.chainLen, 0).applyEuler(L.pivot.rotation).add(L.anchor);
      lanternShaderPos[i].copy(tmpLanternWorld);
    }
  };

  // ---- Pointer parallax + interactive water mouse-splash & ripple trail ----
  let targetPx = 0;
  let targetPy = 0;
  let curPx = 0;
  let curPy = 0;
  let lastPtrX = 0;
  let lastPtrY = 0;
  let lastMoveRippleAt = -10;
  let isDragging = false;
  const raycaster = new THREE.Raycaster();
  const ptrNdc = new THREE.Vector2();
  const hitPt = new THREE.Vector3();
  const waterPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 2.92);

  const projectPointerToWater = (clientX: number, clientY: number): boolean => {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return false;
    ptrNdc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ptrNdc, camera);
    if (raycaster.ray.intersectPlane(waterPlane, hitPt)) {
      if (hitPt.x >= -8.5 && hitPt.x <= 4.0 && hitPt.z >= -5.5 && hitPt.z <= 7.5) {
        return true;
      }
    }
    return false;
  };

  const onPointerMove = (e: PointerEvent) => {
    const w = window.innerWidth || 1;
    const h = window.innerHeight || 1;
    targetPx = ((e.clientX / w) - 0.5) * 2;
    targetPy = ((e.clientY / h) - 0.5) * 2;

    const dx = e.clientX - lastPtrX;
    const dy = e.clientY - lastPtrY;
    const speed = Math.hypot(dx, dy);
    lastPtrX = e.clientX;
    lastPtrY = e.clientY;

    if (isDragging) {
      injectPhysicsImpulse(-dx * 0.055, -dy * 0.055, 0);
    }

    // Natural water splash & ripple trail when moving mouse across the window
    if (speed > 2.5 && elapsed - lastMoveRippleAt > 0.1) {
      lastMoveRippleAt = elapsed;
      if (projectPointerToWater(e.clientX, e.clientY)) {
        triggerWaterRipple(hitPt.x, hitPt.z, Math.min(0.95, 0.28 + speed * 0.018));
        if (speed > 22) {
          spawnSplashes(hitPt.x, hitPt.z, Math.min(3, Math.floor(speed / 22)));
        }
      } else {
        // Map horizontal cursor sweep across upper cave to a gentle water wake
        wakeTarget.set(targetPx * 4.2, 0.8 + targetPy * 1.4);
        lastWaterActivityAt = elapsed;
      }
    }
  };

  const onPointerDown = (e: PointerEvent) => {
    isDragging = true;
    lastPtrX = e.clientX;
    lastPtrY = e.clientY;
    if (projectPointerToWater(e.clientX, e.clientY)) {
      triggerWaterRipple(hitPt.x, hitPt.z, 1.3);
      spawnSplashes(hitPt.x, hitPt.z, 7);
    }
  };

  const onPointerUp = () => {
    isDragging = false;
  };

  window.addEventListener("pointermove", onPointerMove, { passive: true });
  canvas.addEventListener("pointerdown", onPointerDown, { passive: true });
  window.addEventListener("pointerup", onPointerUp, { passive: true });

  // ---- Graphics Quality & FPS Cap ----
  let qualityMode: QualityPreset | "auto" = options.quality ?? "balanced";
  let activeQuality: QualityPreset = qualityMode === "auto" ? "balanced" : qualityMode;
  let fpsCap: FpsCap = options.fpsCap ?? 60;
  let useBloom = true;
  let lastQualityChange = 0;
  let rollingFrameMs = 16.6;
  let measuredFps = 60;

  let camZOffset = 0;
  let camXOffset = 0;

  const applyQualitySettings = (q: QualityPreset) => {
    activeQuality = q;
    const w = canvas.clientWidth || window.innerWidth || 1;
    const h = canvas.clientHeight || window.innerHeight || 1;
    const nativeDpr = window.devicePixelRatio || 1;

    if (q === "low") {
      useBloom = false;
      renderer.shadowMap.enabled = false;
      sunLight.castShadow = false;
      dust.visible = false;
      mistPoints.visible = false;
      fallDropPoints.visible = false;
      for (const r of rayMeshes) r.visible = false;
      renderer.setPixelRatio(Math.min(nativeDpr, 0.9));
    } else if (q === "balanced") {
      useBloom = true;
      bloomPass.strength = 0.22;
      renderer.shadowMap.enabled = true;
      sunLight.castShadow = true;
      dust.visible = true;
      mistPoints.visible = true;
      fallDropPoints.visible = true;
      for (const r of rayMeshes) r.visible = true;
      renderer.setPixelRatio(Math.min(nativeDpr, 1.5));
    } else {
      useBloom = true;
      bloomPass.strength = q === "ultra" ? 0.28 : 0.24;
      renderer.shadowMap.enabled = true;
      sunLight.castShadow = true;
      dust.visible = true;
      mistPoints.visible = true;
      fallDropPoints.visible = true;
      for (const r of rayMeshes) r.visible = true;
      renderer.setPixelRatio(Math.min(nativeDpr, 2));
    }
    renderer.setSize(w, h, false);
    const dpr = renderer.getPixelRatio();
    composer.setPixelRatio(dpr);
    composer.setSize(w, h);
    bloomPass.setSize(w, h);
  };

  // ---- Mining Animation ----
  const CYCLE = 1.15;
  const HIT_PHASE = 0.6;
  const REST = -0.92;
  const RAISE = -2.02;
  const HIT = -1.08;
  const easeOut = (t: number) => 1 - (1 - t) * (1 - t);
  const swingAngle = (ph: number) => {
    if (ph < 0.42) return REST + (RAISE - REST) * easeOut(ph / 0.42);
    if (ph < HIT_PHASE) {
      const t = (ph - 0.42) / (HIT_PHASE - 0.42);
      return RAISE + (HIT - RAISE) * (t * t);
    }
    const t = (ph - HIT_PHASE) / (1 - HIT_PHASE);
    const sm = t * t * (3 - 2 * t);
    return HIT + (REST - HIT) * sm;
  };

  // ---- Sizing ----
  const reduceMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const resize = () => {
    const w = canvas.clientWidth || window.innerWidth || 1;
    const h = canvas.clientHeight || window.innerHeight || 1;
    const aspect = w / h;
    applyQualitySettings(activeQuality);
    const baseTan = Math.tan(THREE.MathUtils.degToRad(46 / 2));
    const targetTanH = aspect < 1 ? 0.78 : 0.72;
    const tanV = Math.max(baseTan, targetTanH / aspect);
    camZOffset = aspect < 1 ? Math.min(2.6, (1 - aspect) * 4.2) : 0;
    camXOffset = aspect < 1 ? Math.min(0.45, (1 - aspect) * 0.75) : 0;
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(tanV));
    camera.aspect = aspect;
    camera.updateProjectionMatrix();
    if (reduceMotion && !destroyed) {
      if (useBloom) composer.render();
      else renderer.render(scene, camera);
    }
  };
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  resize();

  // ---- Single Optimized Render Loop with FPS Cap & Background Tab Pause ----
  let elapsed = 0;
  let raf = 0;
  let hitFlash = 0;
  let shake = 0;
  let prevPhase = 0;
  let destroyed = false;
  let paused = typeof document !== "undefined" && document.hidden;
  let lastRenderMs = performance.now();
  let lastStepMs = lastRenderMs;

  const doHit = (flashLevel: number) => {
    hitFlash = flashLevel;
    shake = 1;
    spawnChips(14);
    spawnSparks();
  };

  const frame = (dt: number) => {
    elapsed += dt;
    const t = elapsed;

    // Environment physics (window movement -> water slosh + pendulum lanterns)
    stepEnvironmentPhysics(dt, t);

    // Steve swing + torso lean
    const phase = (t % CYCLE) / CYCLE;
    if (prevPhase < HIT_PHASE && phase >= HIT_PHASE) doHit(1);
    prevPhase = phase;
    const armAngle = swingAngle(phase);
    rightArmPivot.rotation.x = armAngle;
    leftArmPivot.rotation.x = -0.58 + Math.sin(t * 2.2) * 0.1;
    upperBody.rotation.x = 0.14 + (armAngle - REST) * -0.07;
    steve.position.y = PLATFORM_TOP - 0.02 + Math.sin(t * 2.0) * 0.008;

    // Impact feedback
    hitFlash = Math.max(0, hitFlash - dt * 5.2);
    shake *= Math.exp(-dt * 9);
    impactLight.intensity = hitFlash * 32;
    impactGlow.material.opacity = hitFlash * 0.9;
    impactGlow.scale.setScalar(1.7 + hitFlash * 1.1);
    crackMat.opacity = Math.min(1, 0.78 + 0.12 * Math.sin(t * 3.0) + hitFlash * 0.22);

    // Smooth, organic lantern light flicker (no harsh brightness jumps)
    for (let i = 0; i < lanternRigs.length; i++) {
      const L = lanternRigs[i];
      L.light.intensity =
        L.baseIntensity +
        0.72 * Math.sin(t * 1.85 + L.phase) +
        0.38 * Math.sin(t * 3.15 + L.phase * 1.7);
    }

    // Ore pulse
    for (let i = 0; i < oreGlowMats.length; i++) {
      oreGlowMats[i].emissiveIntensity = 1.0 + 0.22 * Math.sin(t * 1.7 + i * 1.3);
    }

    // Water + waterfall + god rays + seamless mist
    waterMat.uniforms.uTime.value = t;
    waterMat.uniforms.uCam.value.copy(camera.position);
    for (const fm of fallMats) fm.uniforms.uTime.value = t;
    for (const rm of rayMats) rm.uniforms.uTime.value = t;

    if (mistPoints.visible) {
      for (let i = 0; i < MIST_N; i++) {
        const m = mistData[i];
        const rise = 0.5 - 0.5 * Math.cos(t * m.speed * 1.4 + m.phase);
        mistPos[i * 3] = m.x + Math.sin(t * m.speed + m.phase) * 0.24;
        mistPos[i * 3 + 1] = m.y + rise * 0.62;
        mistPos[i * 3 + 2] = m.z + Math.cos(t * m.speed + m.phase) * 0.2;
      }
      mistGeo.attributes.position.needsUpdate = true;
    }

    if (fallDropPoints.visible) {
      for (let i = 0; i < FALL_DROP_N; i++) {
        const d = fallDrops[i];
        d.vy -= 5.8 * dt;
        d.x += d.vx * dt;
        d.y += d.vy * dt;
        d.z += d.vz * dt;
        if (d.y < -2.92) {
          // Respawn smoothly at one of the 3 cascade lips
          const tier = d.tier;
          d.x = -5.0 + (Math.sin(t * 7.1 + i * 2.3) * 0.55);
          d.y = tier === 0 ? 3.25 : tier === 1 ? 1.05 : -0.95;
          d.z = tier === 0 ? -5.15 : tier === 1 ? -4.35 : -3.55;
          d.vx = Math.cos(i * 1.7 + t) * 0.25;
          d.vy = -(1.4 + (i % 5) * 0.35);
          d.vz = 0.4 + (i % 4) * 0.14;
        }
        fallDropPos[i * 3] = d.x;
        fallDropPos[i * 3 + 1] = d.y;
        fallDropPos[i * 3 + 2] = d.z;
      }
      fallDropGeo.attributes.position.needsUpdate = true;
    }

    // Particles
    updateChips(dt);
    updateSparks(dt);
    updateSplashes(dt);
    if (dust.visible) updateDust(t);

    // Smooth camera drift + pointer parallax + small hit shake
    curPx += (targetPx - curPx) * Math.min(1, dt * 4);
    curPy += (targetPy - curPy) * Math.min(1, dt * 4);
    const sx = Math.sin(t * 68) * 0.025 * shake;
    const sy = Math.cos(t * 81) * 0.02 * shake;
    camera.position.set(
      CAM_POS.x + camXOffset + Math.sin(t * 0.22) * 0.1 + curPx * 0.18 + sx,
      CAM_POS.y + Math.sin(t * 0.29) * 0.06 - curPy * 0.1 + sy,
      CAM_POS.z + camZOffset,
    );
    camera.lookAt(
      CAM_LOOK.x + camXOffset * 0.5 + Math.sin(t * 0.22) * 0.04 + curPx * 0.06 + sx * 0.6,
      CAM_LOOK.y + Math.sin(t * 0.29) * 0.03 - curPy * 0.04 + sy * 0.6,
      CAM_LOOK.z,
    );

    if (useBloom) composer.render();
    else renderer.render(scene, camera);
  };

  const tick = (now: number) => {
    if (destroyed || paused) return;
    raf = requestAnimationFrame(tick);

    // FPS cap enforcement (allow 1.5ms jitter margin for 60Hz vsync alignment)
    const minInterval = 1000 / fpsCap - 1.5;
    if (now - lastRenderMs < minInterval) return;

    const rawMs = now - lastStepMs;
    lastRenderMs = now;
    lastStepMs = now;
    const dt = Math.min(Math.max(rawMs / 1000, 0.001), 0.05);

    const t0 = performance.now();
    frame(dt);
    const workMs = performance.now() - t0;

    rollingFrameMs = rollingFrameMs * 0.92 + rawMs * 0.08;
    measuredFps = Math.round(1000 / Math.max(1, rollingFrameMs));

    // Adaptive quality management when in "auto" mode
    if (qualityMode === "auto" && now - lastQualityChange > 6000) {
      if (workMs > 18 && activeQuality !== "low") {
        const next: QualityPreset = activeQuality === "ultra" ? "high" : activeQuality === "high" ? "balanced" : "low";
        applyQualitySettings(next);
        lastQualityChange = now;
      } else if (workMs < 7 && activeQuality !== "high") {
        const next: QualityPreset = activeQuality === "low" ? "balanced" : "high";
        applyQualitySettings(next);
        lastQualityChange = now;
      }
    }
  };

  const onVisibilityChange = () => {
    if (destroyed) return;
    if (document.hidden) {
      paused = true;
      cancelAnimationFrame(raf);
    } else {
      paused = false;
      const now = performance.now();
      lastRenderMs = now;
      lastStepMs = now;
      if (typeof window !== "undefined") {
        prevWinX = window.screenX;
        prevWinY = window.screenY;
      }
      if (!reduceMotion) raf = requestAnimationFrame(tick);
    }
  };
  document.addEventListener("visibilitychange", onVisibilityChange);

  if (reduceMotion) {
    prevPhase = HIT_PHASE + 0.05;
    doHit(0.65);
    frame(0);
  } else if (!paused) {
    raf = requestAnimationFrame(tick);
  }

  let audioLevel: number | null = options.audioLevel ?? null;
  let state: AgentState = options.state ?? "mining";
  void audioLevel;
  void state;

  return {
    setState(next: AgentState) {
      state = next;
    },
    setAudioLevel(level: number | null) {
      audioLevel = level;
    },
    setQuality(q: QualityPreset | "auto") {
      qualityMode = q;
      if (q !== "auto") applyQualitySettings(q);
    },
    setFpsCap(fps: FpsCap) {
      fpsCap = fps;
    },
    applyImpulse(ix: number, iy: number) {
      injectPhysicsImpulse(ix, iy, 0);
      spawnSplashes(-1.5, 1.0, 6);
      triggerWaterRipple(-1.5, 1.0, 1.25);
    },
    getMetrics(): PerformanceMetrics {
      return {
        fps: measuredFps,
        frameMs: Math.round(rollingFrameMs * 10) / 10,
        quality: activeQuality,
        fpsCap,
        settled: physicsSettled,
      };
    },
    destroy() {
      destroyed = true;
      cancelAnimationFrame(raf);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      window.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointerup", onPointerUp);
      ro.disconnect();
      composer.dispose();
      rt.dispose();
      boxGeo.dispose();
      scene.traverse((o) => {
        const mesh = o as THREE.Mesh & THREE.Sprite & THREE.Points;
        if (mesh.geometry && mesh.geometry !== boxGeo) mesh.geometry.dispose();
        const mat = mesh.material;
        if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
        else if (mat) mat.dispose();
      });
      Object.values(bt.maps).forEach((t) => t.dispose());
      Object.values(bt.bumps).forEach((t) => t.dispose());
      bt.ores.forEach((o) => {
        o.map.dispose();
        o.glow.dispose();
        o.bump.dispose();
      });
      Object.values(pt).forEach((v) => {
        if (v && typeof v === "object" && "dispose" in v) (v as THREE.Texture).dispose();
      });
      glowTex.dispose();
      crackTex.dispose();
      sunTex.dispose();
      renderer.dispose();
    },
  };
}
