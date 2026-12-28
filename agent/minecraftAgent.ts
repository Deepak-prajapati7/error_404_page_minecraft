// Realistic shader-lit Minecraft cave 404 scene with:
// - Window movement inertia/slosh & pendulum physics (lanterns + water + particles)
// - Water with true planar reflections, depth-based refraction/absorption, caustics & lantern glints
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

// ---- Smoothness tuning ----
const PHYSICS_STEP = 1 / 120;
// Wave simulation grid covering the 19 x 16 lake
const WAVE_NX = 128;
const WAVE_NZ = 108;
const WAVE_SPEED = 0.028; // travel speed of waves (keep below 0.4)
const WAVE_DECAY = 0.998; // closer to 1 = waves last longer
const WAVE_SLOSH = 0.01; // wave size from moving the window
const WAVE_DROP = 0.085; // wave size from clicks and the mouse
const WATER_STIFFNESS = 6.0; // higher = water answers movement sooner (was 1.45)
const WATER_DAMPING = 0.9; // higher = water calms down sooner (was 0.32)
const WATER_PUSH = 2.0; // wave strength, raised to match the stiffer water
const WATER_Y = -2.38; // height of the lake surface
// Lantern speed: 1 = old speed, lower = slower. Swing distance stays the same.
const LANTERN_TEMPO = 0.3;
// How gently a push (window move, drag, click) reaches a lantern. Lower = softer.
const LANTERN_EASE = 2.2;

// ---- Shaders ----

const WATER_COMMON = /* glsl */ `
uniform float uTime;
uniform float uSloshX;
uniform float uSloshZ;
uniform float uWaveActivity;
uniform sampler2D uWave;

float waveSim(vec2 p) {
  return texture2D(uWave, (p - vec2(-12.0, -6.5)) / vec2(19.0, 16.0)).r;
}
// Slow, low swell that stays alive even when the wave simulation is calm
float swell(vec2 p, float t) {
  return (0.008 * sin(dot(p, vec2(1.3, 0.6)) + t * 0.55)
        + 0.006 * sin(dot(p, vec2(-0.7, 1.9)) - t * 0.47)
        + 0.003 * sin(dot(p, vec2(2.4, -2.1)) + t * 0.71)) * (0.55 + 0.45 * uWaveActivity);
}
float surfaceHeight(vec2 p, float t) {
  float rawTilt = p.x * uSloshX * 0.012 + p.y * uSloshZ * 0.008;
  float tilt = rawTilt / sqrt(1.0 + (rawTilt * rawTilt) / (0.08 * 0.08));
  return swell(p, t) + tilt + waveSim(p);
}
`;

const WATER_VERT = /* glsl */ `
${WATER_COMMON}
uniform mat4 uReflectMatrix;
varying vec3 vWorld;
varying vec4 vReflectCoord;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vReflectCoord = uReflectMatrix * wp;
  wp.y += surfaceHeight(wp.xz, uTime);
  vWorld = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const WATER_FRAG = /* glsl */ `
precision highp float;
${WATER_COMMON}
uniform vec3 uCam;
uniform float uSloshEnergy;
uniform float uWetness;
uniform vec2 uPointerWake;
uniform vec3 uLanternPos[4];
uniform float uUseRT;
uniform sampler2D uRefract;
uniform sampler2D uDepth;
uniform sampler2D uReflect;
uniform vec2 uResolution;
uniform mat4 uInvViewProj;
varying vec3 vWorld;
varying vec4 vReflectCoord;

float hash(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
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
// Value noise slope (analytic derivative), for soft irregular ripples
vec2 noiseSlope(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  float a = hash(i), b = hash(i + vec2(1.0, 0.0));
  float c = hash(i + vec2(0.0, 1.0)), d = hash(i + vec2(1.0, 1.0));
  return du * (vec2(b - a, c - a) + (a - b - c + d) * u.yx);
}
vec2 rippleSlope(vec2 p, float t) {
  // Fade fine detail with distance so the far water does not sparkle
  float px = max(length(fwidth(p)), 0.001);
  vec2 s = noiseSlope(p * 1.4 + vec2(t * 0.11, -t * 0.07)) * 0.045;
  s += noiseSlope(p * 3.1 + vec2(-t * 0.13, t * 0.17) + 7.3) * 0.028;
  s += noiseSlope(p * 6.7 + vec2(t * 0.23, t * 0.19) + 19.1) * 0.015 * clamp(1.6 - px * 9.0, 0.0, 1.0);
  s += noiseSlope(p * 13.0 + vec2(-t * 0.31, -t * 0.22) + 41.7) * 0.007 * clamp(1.4 - px * 16.0, 0.0, 1.0);
  return s;
}
float caustic(vec2 p, float t) {
  vec2 q = p * 2.4 + 0.45 * vec2(noise(p * 1.7 + t * 0.12), noise(p * 1.7 - t * 0.1 + 5.0));
  float a = 1.0 - abs(noise(q + vec2(t * 0.16, t * 0.09)) * 2.0 - 1.0);
  float b = 1.0 - abs(noise(q * 1.3 - vec2(t * 0.11, t * 0.15) + 9.0) * 2.0 - 1.0);
  return pow(a * b, 5.0);
}
vec3 worldFromDepth(vec2 uv) {
  float d = texture2D(uDepth, uv).x;
  vec4 w = uInvViewProj * vec4(vec3(uv, d) * 2.0 - 1.0, 1.0);
  return w.xyz / w.w;
}
// GGX highlight from one light
float glint(vec3 n, vec3 v, vec3 l, float rough) {
  vec3 h = normalize(l + v);
  float a2 = rough * rough * rough * rough;
  float nh = max(dot(n, h), 0.0);
  float d = nh * nh * (a2 - 1.0) + 1.0;
  float f = 0.02 + 0.98 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
  return a2 / (3.14159 * d * d) * f * max(dot(n, l), 0.0);
}

void main() {
  vec2 p = vWorld.xz;
  float t = uTime;

  float e = 0.12;
  vec2 slope = vec2(
    surfaceHeight(p + vec2(e, 0.0), t) - surfaceHeight(p - vec2(e, 0.0), t),
    surfaceHeight(p + vec2(0.0, e), t) - surfaceHeight(p - vec2(0.0, e), t)
  ) / (2.0 * e) * (2.4 + uSloshEnergy * 0.6);
  slope += rippleSlope(p, t) * (0.55 + 0.45 * uWaveActivity);
  vec3 n = normalize(vec3(-slope.x, 1.0, -slope.y));

  vec3 v = normalize(uCam - vWorld);
  float fres = 0.02 + 0.98 * pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0);

  vec3 scatter = vec3(0.004, 0.030, 0.042);
  vec3 col;
  float alpha = 1.0;

  if (uUseRT > 0.5) {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float under0 = max(0.0, vWorld.y - worldFromDepth(uv).y);

    // Refraction: bend the view of the lake bed, more where it is deeper
    vec2 ruv = uv + n.xz * 0.045 * clamp(under0 * 1.6, 0.0, 1.0);
    vec3 bed = worldFromDepth(ruv);
    if (bed.y > vWorld.y - 0.01) { ruv = uv; bed = worldFromDepth(uv); }
    float under = max(0.0, vWorld.y - bed.y);
    float path = min(distance(vWorld, bed), 6.0);

    vec3 refr = texture2D(uRefract, ruv).rgb;
    float c = caustic(bed.xz + n.xz * 0.35, t) * smoothstep(0.02, 0.18, under) * exp(-under * 1.1);
    refr = refr * (1.0 + c * 3.5) + vec3(0.02, 0.09, 0.11) * c;

    // Beer-Lambert: red fades first, leaving a blue-green depth
    vec3 trans = exp(-vec3(1.25, 0.48, 0.36) * path);
    vec3 body = refr * trans + scatter * (1.0 - exp(-path * 0.8));

    // Real mirrored scene, smeared vertically by the ripples
    vec2 muv = vReflectCoord.xy / vReflectCoord.w + vec2(n.x * 0.055, n.z * 0.085);
    float smear = 0.0025 + length(n.xz) * 0.018;
    vec3 refl = texture2D(uReflect, muv).rgb * 0.4
              + (texture2D(uReflect, muv + vec2(0.0, smear)).rgb
               + texture2D(uReflect, muv - vec2(0.0, smear)).rgb) * 0.2
              + (texture2D(uReflect, muv + vec2(0.0, smear * 2.4)).rgb
               + texture2D(uReflect, muv - vec2(0.0, smear * 2.4)).rgb) * 0.1;

    col = mix(body, refl, clamp(fres * 1.5 + 0.035, 0.0, 1.0));

    // Thin broken foam line where water meets rock
    float edge = 1.0 - smoothstep(0.0, 0.09, under0);
    float foam = edge * smoothstep(0.3, 0.9, noise(p * 9.0 + vec2(t * 0.25, -t * 0.18)));
    col += vec3(0.04, 0.07, 0.085) * foam;
    // Soft blend into the shoreline
    col = mix(texture2D(uRefract, uv).rgb, col, smoothstep(0.0, 0.025, under0));
  } else {
    // Low quality: no extra render passes
    col = mix(vec3(0.006, 0.026, 0.044), vec3(0.04, 0.075, 0.11), fres);
    alpha = clamp(mix(0.6, 0.96, fres * 1.6), 0.0, 0.96);
  }

  // Sharp glints from the swinging lanterns
  vec3 lanternCols[4];
  lanternCols[0] = vec3(0.20, 0.85, 1.10);
  lanternCols[1] = vec3(1.20, 0.60, 0.18);
  lanternCols[2] = vec3(1.20, 0.55, 0.14);
  lanternCols[3] = vec3(1.20, 0.60, 0.18);
  for (int i = 0; i < 4; i++) {
    vec3 toL = uLanternPos[i] - vWorld;
    float fall = 1.0 / (1.0 + dot(toL, toL) * 0.035);
    vec3 l = normalize(toL);
    col += lanternCols[i] * min(glint(n, v, l, 0.16), 6.0) * fall * 1.6;
    col += lanternCols[i] * pow(max(dot(n, normalize(l + v)), 0.0), 24.0) * fall * 0.018;
  }

  // Daylight from the cave opening, and purple spill from the geode
  vec3 sunL = normalize(vec3(-5.5, 3.2, -4.5) - vWorld);
  col += vec3(1.0, 0.93, 0.80) * min(glint(n, v, sunL, 0.12), 5.0) * 0.9;
  vec3 gemL = vec3(-3.1, -1.5, -3.8) - vWorld;
  col += vec3(0.45, 0.12, 0.85) * glint(n, v, normalize(gemL), 0.3) / (1.0 + dot(gemL, gemL) * 0.25);

  // Mouse wake and light on wave crests
  col += vec3(0.08, 0.2, 0.26) * exp(-length(p - uPointerWake) * 1.2) * 0.12 * uWetness;
  float wave = waveSim(p);
  col *= 1.0 - min(0.3, max(0.0, -wave) * 1.4);
  col += vec3(0.08, 0.2, 0.26) * max(0.0, wave) * 1.1;

  gl_FragColor = vec4(col, alpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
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
  damp: number;
  breezeFreqZ: number;
  breezeFreqX: number;
  breezeFreqY: number;
  inertiaScale: number;
  angleX: number;
  angleZ: number;
  velX: number;
  velZ: number;
  // Pushes waiting to be eased into the velocity (two stages, so force never jumps)
  kickX: number;
  kickZ: number;
  easeX: number;
  easeZ: number;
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

  // Post-processing HDR composer (zero MSAA stall on HalfFloat RT + half-res bloom for locked 60 FPS)
  const initW = canvas.clientWidth || window.innerWidth || 1280;
  const initH = canvas.clientHeight || window.innerHeight || 720;
  const rt = new THREE.WebGLRenderTarget(initW, initH, {
    type: THREE.HalfFloatType,
  });
  const composer = new EffectComposer(renderer, rt);
  const renderPass = new RenderPass(scene, camera);
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(Math.max(1, initW >> 1), Math.max(1, initH >> 1)),
    0.24,
    0.42,
    0.96,
  );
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

  for (let cx = -10.5; cx <= 5.5; cx += 1) {
    for (let cz = -5.5; cz <= 7.5; cz += 1) {
      if (cx >= 3.5 && cz >= 0.5) {
        const h = 1.15;
        const t = weighted([["moss", 46], ["stone", 30], ["mossSide", 16], ["gravel", 8]]);
        const key =
          t === "moss" ? variant("moss", 3) :
          t === "stone" ? variant("stone", 3) :
          t === "mossSide" ? variant("mossSide", 2) : "gravel0";
        put(key, cx, FLOOR + h / 2, cz, { sy: h });
      } else if (cx >= 2.5 && cz >= 0.5) {
        // Submerged shallow step transitioning into the raised platform
        const h = 0.52;
        put(variant("moss", 3), cx, FLOOR + h / 2, cz, { sy: h });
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
    ["mossSide0", -6.5, -2.55, 1.5, { sy: 0.9 }],
    ["moss0", -5.8, -2.62, 2.5, { sy: 0.76 }],
    ["mossSide1", -1.6, -2.6, 0.2, { sy: 0.8 }],
    ["stone2", -0.6, -2.64, -0.4, { sy: 0.72 }],
    ["moss0", 2.4, -2.55, -0.5, { sy: 0.9 }],
    ["mossSide1", 2.6, -2.58, 2.6, { sy: 0.84 }],
    ["moss0", 3.5, -2.42, -1.6, { sy: 1.16 }],
    ["deep1", 4.5, -2.38, -2.5, { sy: 1.24 }],
    ["mossSide0", 4.5, -2.42, -0.4, { sy: 1.16 }],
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
    const omegaTable = [2.45, 1.92, 2.78, 2.18];
    const dampTable = [0.24, 0.18, 0.29, 0.21];
    const freqZTable = [0.53, 0.67, 0.81, 0.61];
    const freqXTable = [0.43, 0.57, 0.49, 0.69];
    const freqYTable = [0.31, 0.41, 0.37, 0.47];
    const inertiaTable = [0.85, 1.15, 0.72, 1.05];

    lanternRigs.push({
      pivot,
      body,
      light: pl,
      anchor: new THREE.Vector3(x, anchorY, z),
      chainLen: chainLen + 0.34,
      omega: omegaTable[idx % omegaTable.length] * LANTERN_TEMPO,
      damp: dampTable[idx % dampTable.length] * LANTERN_TEMPO,
      breezeFreqZ: freqZTable[idx % freqZTable.length] * LANTERN_TEMPO,
      breezeFreqX: freqXTable[idx % freqXTable.length] * LANTERN_TEMPO,
      breezeFreqY: freqYTable[idx % freqYTable.length] * LANTERN_TEMPO,
      inertiaScale: inertiaTable[idx % inertiaTable.length],
      angleX: 0,
      angleZ: 0,
      velX: Math.cos(idx * 2.3) * 0.09 * LANTERN_TEMPO,
      velZ: Math.sin(idx * 1.9) * 0.13 * LANTERN_TEMPO,
      kickX: 0,
      kickZ: 0,
      easeX: 0,
      easeZ: 0,
      baseIntensity: kind === "soul" ? 14.5 : 16.0,
      phase: idx * 2.37,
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

  // ---- Sunlit Cave Opening & God Rays ----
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

  let waveCur = new Float32Array(WAVE_NX * WAVE_NZ);
  let wavePrev = new Float32Array(WAVE_NX * WAVE_NZ);
  const waveData = new Uint16Array(WAVE_NX * WAVE_NZ);
  const waveTex = new THREE.DataTexture(waveData, WAVE_NX, WAVE_NZ, THREE.RedFormat, THREE.HalfFloatType);
  waveTex.minFilter = THREE.LinearFilter;
  waveTex.magFilter = THREE.LinearFilter;
  waveTex.needsUpdate = true;
  let waveClock = 0;
  const cellX = (i: number) => -12 + ((i + 0.5) * 19) / WAVE_NX;
  const cellZ = (j: number) => -6.5 + ((j + 0.5) * 16) / WAVE_NZ;

  // Where a window push lifts or lowers the water: opposite sides of the pool, broken up unevenly
  const bump = (v: number, c: number) => Math.exp(-((v - c) * (v - c)) / 0.8);
  const sloshShapeX = new Float32Array(WAVE_NX * WAVE_NZ);
  const sloshShapeZ = new Float32Array(WAVE_NX * WAVE_NZ);
  for (let j = 0; j < WAVE_NZ; j++) {
    for (let i = 0; i < WAVE_NX; i++) {
      const x = cellX(i);
      const z = cellZ(j);
      sloshShapeX[j * WAVE_NX + i] = (bump(x, -6.4) - bump(x, 1.9)) * (0.65 + 0.35 * Math.sin(z * 1.9 + Math.sin(z * 0.7) * 2));
      sloshShapeZ[j * WAVE_NX + i] = (bump(z, -3.6) - bump(z, 4.2)) * (0.65 + 0.35 * Math.sin(x * 1.7 + Math.sin(x * 0.6) * 2));
    }
  }

  // Changing velocity (not height) lets each disturbance grow smoothly instead of popping
  const sloshWaves = (dx: number, dz: number) => {
    if (dx === 0 && dz === 0) return;
    for (let k = 0; k < wavePrev.length; k++) {
      wavePrev[k] -= (sloshShapeX[k] * dx + sloshShapeZ[k] * dz) * WAVE_SLOSH;
    }
  };

  const dropWave = (x: number, z: number, strength: number) => {
    const ci = Math.round(((x + 12) / 19) * WAVE_NX - 0.5);
    const cj = Math.round(((z + 6.5) / 16) * WAVE_NZ - 0.5);
    for (let j = Math.max(0, cj - 5); j <= Math.min(WAVE_NZ - 1, cj + 5); j++) {
      for (let i = Math.max(0, ci - 5); i <= Math.min(WAVE_NX - 1, ci + 5); i++) {
        const d2 = (i - ci) * (i - ci) + (j - cj) * (j - cj);
        wavePrev[j * WAVE_NX + i] += Math.exp(-d2 / 6) * strength * WAVE_DROP;
      }
    }
  };

  const stepWaves = (dt: number) => {
    waveClock += dt;
    while (waveClock >= PHYSICS_STEP) {
      waveClock -= PHYSICS_STEP;
      for (let j = 0; j < WAVE_NZ; j++) {
        const row = j * WAVE_NX;
        const up = j > 0 ? -WAVE_NX : 0;
        const down = j < WAVE_NZ - 1 ? WAVE_NX : 0;
        for (let i = 0; i < WAVE_NX; i++) {
          const k = row + i;
          const h = waveCur[k];
          const lap =
            waveCur[i > 0 ? k - 1 : k] + waveCur[i < WAVE_NX - 1 ? k + 1 : k] + waveCur[k + up] + waveCur[k + down] - 4 * h;
          const next = (h + (h - wavePrev[k]) * WAVE_DECAY + WAVE_SPEED * lap) * 0.9995;
          wavePrev[k] = Math.max(-0.45, Math.min(0.45, next));
        }
      }
      const swap = waveCur;
      waveCur = wavePrev;
      wavePrev = swap;
    }
    // Blend the last two steps so motion stays even at any frame rate
    const a = waveClock / PHYSICS_STEP;
    for (let k = 0; k < waveData.length; k++) {
      waveData[k] = THREE.DataUtils.toHalfFloat(wavePrev[k] + (waveCur[k] - wavePrev[k]) * a);
    }
    waveTex.needsUpdate = true;
  };

  // ---- Interactive Shader Lake Water ----
  // Refraction (scene + depth below the surface) and reflection (mirrored camera)
  const refractRT = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType,
    depthTexture: new THREE.DepthTexture(1, 1),
  });
  const reflectRT = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType });
  const reflectMatrix = new THREE.Matrix4();
  const waterMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uCam: { value: new THREE.Vector3() },
      uSloshX: { value: 0 },
      uSloshZ: { value: 0 },
      uSloshEnergy: { value: 0 },
      uBounce: { value: 0 },
      uWetness: { value: 1 },
      uWaveActivity: { value: 1 },
      uPointerWake: { value: new THREE.Vector2(-2.0, 1.0) },
      uWave: { value: waveTex },
      uLanternPos: { value: lanternShaderPos },
      uUseRT: { value: 1 },
      uRefract: { value: refractRT.texture },
      uDepth: { value: refractRT.depthTexture },
      uReflect: { value: reflectRT.texture },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uReflectMatrix: { value: reflectMatrix },
      uInvViewProj: { value: new THREE.Matrix4() },
    },
    vertexShader: WATER_VERT,
    fragmentShader: WATER_FRAG,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const lake = new THREE.Mesh(new THREE.PlaneGeometry(19, 16, WAVE_NX, WAVE_NZ), waterMat);
  lake.rotation.x = -Math.PI / 2;
  lake.position.set(-2.5, WATER_Y, 1.5);
  lake.renderOrder = 2;
  scene.add(lake);

  // ---- Water Splash Droplets (triggered on strong slosh or click) ----
  const SPLASH_N = 72;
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
      s.p.set(x + (rnd() - 0.5) * 1.4, -2.3, z + (rnd() - 0.5) * 1.4);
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
        if (s.life <= 0 || s.p.y < -2.42) {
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
  // Critically damped spring that follows the window, so its velocity never jumps
  let winTargetX = 0;
  let winTargetY = 0;
  let winFollowX = 0;
  let winFollowY = 0;
  let smoothWinVx = 0;
  let smoothWinVy = 0;
  const WIN_SPRING = 16;
  // Drag / impulse energy waiting to be fed into the physics over several frames
  let pendingX = 0;
  let pendingY = 0;
  let pendingZ = 0;

  let sloshX = 0;
  let sloshZ = 0;
  let sloshVelX = 0;
  let sloshVelZ = 0;
  let bounceY = 0;
  let bounceVelY = 0;
  let gpuSloshX = 0;
  let gpuSloshZ = 0;
  let gpuSloshEnergy = 0;
  let gpuBounce = 0;
  let physicsSettled = true;
  let lastSplashAt = -10;
  let lastWaterActivityAt = 0;
  let waterWetness = 0;
  let waveActivity = 1;
  const wakeTarget = new THREE.Vector2(-2.0, 1.0);
  const wakeCur = new THREE.Vector2(-2.0, 1.0);

  const triggerWaterRipple = (wx: number, wz: number, strength = 1.0) => {
    dropWave(wx, wz, Math.min(1.5, Math.max(0.25, strength)));
    wakeTarget.set(wx, wz);
    lastWaterActivityAt = elapsed;
    physicsSettled = false;
  };

  const injectPhysicsImpulse = (ix: number, iy: number, iz = 0) => {
    pendingX += Math.max(-7, Math.min(7, ix));
    pendingY += Math.max(-7, Math.min(7, iy));
    pendingZ += Math.max(-7, Math.min(7, iz));
    lastWaterActivityAt = elapsed;
    physicsSettled = false;
  };

  const releaseImpulses = (dt: number) => {
    const k = 1 - Math.exp(-dt * 9);
    const cx = pendingX * k;
    const cy = pendingY * k;
    const cz = pendingZ * k;
    pendingX -= cx;
    pendingY -= cy;
    pendingZ -= cz;
    // Inertia: moving window left (ix < 0) pushes water & lanterns smoothly right (+X)
    sloshWaves(-cx * 0.24 * WATER_PUSH, -cz * 0.16 * WATER_PUSH + cy * 0.1 * WATER_PUSH);
    sloshVelX += -cx * 0.24 * WATER_PUSH;
    sloshVelZ += -cz * 0.16 * WATER_PUSH;
    bounceVelY += cy * 0.2 * WATER_PUSH;

    for (let i = 0; i < lanternRigs.length; i++) {
      const L = lanternRigs[i];
      L.kickZ += -cx * (0.14 * L.inertiaScale) * LANTERN_TEMPO;
      L.kickX += (cy * 0.08 - cz * 0.11) * L.inertiaScale * LANTERN_TEMPO;
    }
  };

  // Small equal sub-steps keep the pendulums fluid even when frame times vary
  const swingLanterns = (dt: number, t: number) => {
    const steps = Math.max(1, Math.ceil(dt / PHYSICS_STEP));
    const h = dt / steps;
    const drive = LANTERN_TEMPO * LANTERN_TEMPO; // breeze force matched to the slower swing
    for (let i = 0; i < lanternRigs.length; i++) {
      const L = lanternRigs[i];
      const w2 = L.omega * L.omega;
      for (let s = 0; s < steps; s++) {
        const st = t - dt + (s + 1) * h;
        const k = 1 - Math.exp(-h * LANTERN_EASE);
        const inZ = L.kickZ * k;
        const inX = L.kickX * k;
        L.kickZ -= inZ;
        L.kickX -= inX;
        L.easeZ += inZ;
        L.easeX += inX;
        const outZ = L.easeZ * k;
        const outX = L.easeX * k;
        L.easeZ -= outZ;
        L.easeX -= outX;
        L.velZ += outZ;
        L.velX += outX;
        // Soft speed limit: extra drag that builds up gradually on fast swings
        L.velZ /= 1 + h * 6 * Math.max(0, Math.abs(L.velZ) - 1.6 * LANTERN_TEMPO);
        L.velX /= 1 + h * 6 * Math.max(0, Math.abs(L.velX) - 1.2 * LANTERN_TEMPO);
        const torqueZ = 0.22 * Math.sin(st * L.breezeFreqZ + L.phase) + 0.08 * Math.sin(st * (L.breezeFreqZ * 1.63) + L.phase * 1.7);
        const torqueX = 0.12 * Math.cos(st * L.breezeFreqX + L.phase * 1.3);
        L.velZ += (-w2 * L.angleZ - L.damp * L.velZ + torqueZ * drive) * h;
        L.velX += (-w2 * L.angleX - L.damp * L.velX + torqueX * drive) * h;
        L.angleZ += L.velZ * h;
        L.angleX += L.velX * h;
      }
    }
  };

  const stepEnvironmentPhysics = (dt: number, t: number) => {
    releaseImpulses(dt);

    // 1. Poll browser window position & low-pass filter velocity for buttery-smooth inertia
    if (typeof window !== "undefined") {
      const wx = window.screenX;
      const wy = window.screenY;
      const dx = wx - prevWinX;
      const dy = wy - prevWinY;
      prevWinX = wx;
      prevWinY = wy;

      const clampedDx = Math.max(-240, Math.min(240, dx));
      const clampedDy = Math.max(-240, Math.min(240, dy));
      winTargetX += clampedDx;
      winTargetY += clampedDy;
      const steps = Math.max(1, Math.ceil(dt / PHYSICS_STEP));
      const h = dt / steps;
      for (let s = 0; s < steps; s++) {
        smoothWinVx += (WIN_SPRING * WIN_SPRING * (winTargetX - winFollowX) - 2 * WIN_SPRING * smoothWinVx) * h;
        smoothWinVy += (WIN_SPRING * WIN_SPRING * (winTargetY - winFollowY) - 2 * WIN_SPRING * smoothWinVy) * h;
        winFollowX += smoothWinVx * h;
        winFollowY += smoothWinVy * h;
      }

      if (Math.hypot(smoothWinVx, smoothWinVy) > 5) {
        // Desynchronized impulses: water gets slow heavy roll, each lantern gets its own independent inertia
        const fx = Math.max(-9.0, Math.min(9.0, smoothWinVx * 0.005));
        const fy = Math.max(-9.0, Math.min(9.0, smoothWinVy * 0.005));
        sloshWaves(-fx * dt * 8.2 * WATER_PUSH, fy * dt * 6.8 * WATER_PUSH);
        sloshVelX += -fx * dt * 8.2 * WATER_PUSH;
        bounceVelY += fy * dt * 6.8 * WATER_PUSH;
        for (let i = 0; i < lanternRigs.length; i++) {
          const L = lanternRigs[i];
          L.kickZ += -fx * dt * (4.4 * L.inertiaScale) * LANTERN_TEMPO;
          L.kickX += fy * dt * (2.6 * L.inertiaScale) * LANTERN_TEMPO;
          L.kickZ = Math.max(-1.8 * LANTERN_TEMPO, Math.min(1.8 * LANTERN_TEMPO, L.kickZ));
          L.kickX = Math.max(-1.4 * LANTERN_TEMPO, Math.min(1.4 * LANTERN_TEMPO, L.kickX));
        }
        lastWaterActivityAt = t;
        physicsSettled = false;

        if (Math.hypot(clampedDx, clampedDy) > 14 && t - lastSplashAt > 0.22) {
          lastSplashAt = t;
          const rx = clampedDx > 0 ? -2.2 : 0.6;
          spawnSplashes(rx, 1.0, 16);
          triggerWaterRipple(rx, 1.1, 0.9);
        }
      }
    }

    // 2. Inactivity dry-out
    const idleFor = t - lastWaterActivityAt;
    const targetWet = idleFor < 3.2 ? 1.0 : Math.max(0, 1 - (idleFor - 3.2) / 1.6);
    waterWetness += (targetWet - waterWetness) * Math.min(1, dt * (targetWet > waterWetness ? 6.0 : 2.8));
    waterMat.uniforms.uWetness.value = waterWetness;

    // Waves slowly, gradually decelerate to near-silent glassy stillness when window stops
    const targetWaveAct = idleFor < 1.2 ? 1.0 : Math.max(0.0, 1.0 - (idleFor - 1.2) / 5.5);
    waveActivity += (targetWaveAct - waveActivity) * Math.min(1, dt * (targetWaveAct > waveActivity ? 3.5 : 0.52));
    waterMat.uniforms.uWaveActivity.value = waveActivity;

    wakeCur.lerp(wakeTarget, Math.min(1, dt * 5.0));
    waterMat.uniforms.uPointerWake.value.copy(wakeCur);

    // 3. Slow, heavy water slosh (slows down gradually and becomes silent, out of sync with lanterns)
    if (!physicsSettled) {
      const kWater = WATER_STIFFNESS;
      const cWater = WATER_DAMPING;
      const subDt = dt * 0.5;
      for (let s = 0; s < 2; s++) {
        const ax = -kWater * sloshX - cWater * sloshVelX;
        const az = -kWater * sloshZ - cWater * sloshVelZ;
        const ay = -kWater * bounceY - cWater * bounceVelY;

        sloshVelX += ax * subDt;
        sloshVelZ += az * subDt;
        bounceVelY += ay * subDt;
        sloshX = Math.max(-5.5, Math.min(5.5, sloshX + sloshVelX * subDt));
        sloshZ = Math.max(-4.5, Math.min(4.5, sloshZ + sloshVelZ * subDt));
        bounceY = Math.max(-3.5, Math.min(3.5, bounceY + bounceVelY * subDt));
      }

      const rawEnergy = Math.min(2.2, Math.hypot(sloshX, sloshVelX / Math.sqrt(WATER_STIFFNESS)));
      const gpuAlpha = 1 - Math.exp(-dt * 14);
      const energyAlpha = 1 - Math.exp(-dt * 7);
      gpuSloshX += (sloshX - gpuSloshX) * gpuAlpha;
      gpuSloshZ += (sloshZ - gpuSloshZ) * gpuAlpha;
      gpuBounce += (bounceY - gpuBounce) * gpuAlpha;
      gpuSloshEnergy += (rawEnergy - gpuSloshEnergy) * energyAlpha;

      waterMat.uniforms.uSloshX.value = gpuSloshX;
      waterMat.uniforms.uSloshZ.value = gpuSloshZ;
      waterMat.uniforms.uSloshEnergy.value = gpuSloshEnergy;
      waterMat.uniforms.uBounce.value = gpuBounce;

      // Independent per-lantern unified pendulum + breeze torque (zero velocity cancellation pause)
      swingLanterns(dt, t);
      let maxLanternMotion = 0;
      for (let i = 0; i < lanternRigs.length; i++) {
        const L = lanternRigs[i];
        maxLanternMotion = Math.max(
          maxLanternMotion,
          Math.abs(L.angleZ),
          Math.abs(L.angleX),
          Math.abs(L.velZ) * 0.25,
          Math.abs(L.velX) * 0.25,
          Math.abs(L.kickZ) + Math.abs(L.easeZ),
          Math.abs(L.kickX) + Math.abs(L.easeX),
        );
      }

      if (
        rawEnergy < 0.0008 &&
        gpuSloshEnergy < 0.0008 &&
        Math.abs(sloshVelX) < 0.001 &&
        Math.abs(bounceVelY) < 0.001 &&
        maxLanternMotion < 0.0008
      ) {
        sloshX = sloshZ = sloshVelX = sloshVelZ = bounceY = bounceVelY = 0;
        gpuSloshX = gpuSloshZ = gpuSloshEnergy = gpuBounce = 0;
        physicsSettled = true;
      }
    } else {
      waterMat.uniforms.uSloshX.value = 0;
      waterMat.uniforms.uSloshZ.value = 0;
      waterMat.uniforms.uSloshEnergy.value = 0;
      waterMat.uniforms.uBounce.value = 0;

      // Even when water is settled, lanterns keep swinging smoothly from unified breeze torque
      swingLanterns(dt, t);
    }

    stepWaves(dt);

    // 4. Apply smooth unified pendulum angles (no separate additive sine wave to cause pauses)
    for (let i = 0; i < lanternRigs.length; i++) {
      const L = lanternRigs[i];
      L.pivot.rotation.z = 0.65 * Math.tanh(L.angleZ / 0.65);
      L.pivot.rotation.x = 0.52 * Math.tanh(L.angleX / 0.52);
      L.pivot.rotation.y = 0.055 * Math.sin(t * L.breezeFreqY + L.phase * 1.4);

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
  const waterPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 2.38);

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
    if (speed > 2.5 && elapsed - lastMoveRippleAt > 0.15) {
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
      for (const r of rayMeshes) r.visible = false;
      renderer.setPixelRatio(Math.min(nativeDpr, 0.9));
    } else if (q === "balanced") {
      useBloom = true;
      bloomPass.strength = 0.22;
      renderer.shadowMap.enabled = true;
      sunLight.castShadow = true;
      dust.visible = true;
      for (const r of rayMeshes) r.visible = true;
      renderer.setPixelRatio(Math.min(nativeDpr, 1.25));
    } else {
      useBloom = true;
      bloomPass.strength = q === "ultra" ? 0.28 : 0.24;
      renderer.shadowMap.enabled = true;
      sunLight.castShadow = true;
      dust.visible = true;
      for (const r of rayMeshes) r.visible = true;
      renderer.setPixelRatio(Math.min(nativeDpr, 1.75));
    }
    renderer.setSize(w, h, false);
    const dpr = renderer.getPixelRatio();

    // Water render targets: off on "low", sharper on "high" and "ultra"
    const useWaterRT = q !== "low";
    waterMat.uniforms.uUseRT.value = useWaterRT ? 1 : 0;
    if (waterMat.transparent === useWaterRT) {
      waterMat.transparent = !useWaterRT;
      waterMat.depthWrite = useWaterRT;
      waterMat.needsUpdate = true;
    }
    renderer.shadowMap.autoUpdate = !useWaterRT;
    const pw = Math.max(1, Math.floor(w * dpr));
    const ph = Math.max(1, Math.floor(h * dpr));
    const refractScale = q === "balanced" ? 0.75 : 1;
    const reflectScale = q === "balanced" ? 0.45 : 0.65;
    refractRT.setSize(Math.max(1, Math.floor(pw * refractScale)), Math.max(1, Math.floor(ph * refractScale)));
    reflectRT.setSize(Math.max(1, Math.floor(pw * reflectScale)), Math.max(1, Math.floor(ph * reflectScale)));
    waterMat.uniforms.uResolution.value.set(pw, ph);

    composer.setPixelRatio(dpr);
    composer.setSize(w, h);
    bloomPass.setSize(Math.max(1, w >> 1), Math.max(1, h >> 1));
  };

  // ---- Water reflection & refraction passes ----
  const mirrorCam = new THREE.PerspectiveCamera();
  const mirrorPoint = new THREE.Vector3(0, WATER_Y, 0);
  const UP = new THREE.Vector3(0, 1, 0);
  const mirrorPlane = new THREE.Plane();
  const clipPlane = new THREE.Vector4();
  const q4 = new THREE.Vector4();
  const camWorld = new THREE.Vector3();
  const lookTarget = new THREE.Vector3();
  const camRot = new THREE.Matrix4();

  const updateMirrorCamera = () => {
    camera.updateMatrixWorld();
    camWorld.setFromMatrixPosition(camera.matrixWorld);
    camRot.extractRotation(camera.matrixWorld);

    mirrorCam.position.subVectors(mirrorPoint, camWorld).reflect(UP).negate().add(mirrorPoint);
    lookTarget.set(0, 0, -1).applyMatrix4(camRot).add(camWorld);
    lookTarget.subVectors(mirrorPoint, lookTarget).reflect(UP).negate().add(mirrorPoint);
    mirrorCam.up.set(0, 1, 0).applyMatrix4(camRot).reflect(UP);
    mirrorCam.lookAt(lookTarget);
    mirrorCam.updateMatrixWorld();
    mirrorCam.projectionMatrix.copy(camera.projectionMatrix);

    reflectMatrix
      .set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1)
      .multiply(mirrorCam.projectionMatrix)
      .multiply(mirrorCam.matrixWorldInverse);

    // Oblique near plane: nothing below the surface appears in the reflection
    mirrorPlane.setFromNormalAndCoplanarPoint(UP, mirrorPoint).applyMatrix4(mirrorCam.matrixWorldInverse);
    clipPlane.set(mirrorPlane.normal.x, mirrorPlane.normal.y, mirrorPlane.normal.z, mirrorPlane.constant);
    const m = mirrorCam.projectionMatrix.elements;
    q4.set((Math.sign(clipPlane.x) + m[8]) / m[0], (Math.sign(clipPlane.y) + m[9]) / m[5], -1, (1 + m[10]) / m[14]);
    clipPlane.multiplyScalar(2 / clipPlane.dot(q4));
    m[2] = clipPlane.x;
    m[6] = clipPlane.y;
    m[10] = clipPlane.z + 1 - 0.003;
    m[14] = clipPlane.w;
  };

  // Effects that sit above the water must not be baked into the refraction image
  const overlayFx: THREE.Object3D[] = [...rayMeshes, dust, splashes, sparks];
  scene.traverse((o) => {
    if ((o as THREE.Sprite).isSprite) overlayFx.push(o);
  });
  const fxVisible: boolean[] = [];

  const draw = () => {
    if (waterMat.uniforms.uUseRT.value > 0.5) {
      updateMirrorCamera();
      waterMat.uniforms.uInvViewProj.value
        .multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
        .invert();
      lake.visible = false;
      renderer.shadowMap.needsUpdate = true; // shadows are computed once per frame

      renderer.setRenderTarget(reflectRT);
      renderer.clear();
      renderer.render(scene, mirrorCam);

      for (let i = 0; i < overlayFx.length; i++) {
        fxVisible[i] = overlayFx[i].visible;
        overlayFx[i].visible = false;
      }
      renderer.setRenderTarget(refractRT);
      renderer.clear();
      renderer.render(scene, camera);
      for (let i = 0; i < overlayFx.length; i++) overlayFx[i].visible = fxVisible[i];

      lake.visible = true;
      renderer.setRenderTarget(null);
    }
    if (useBloom) composer.render();
    else renderer.render(scene, camera);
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
    if (reduceMotion && !destroyed) draw();
  };
  let destroyed = false;
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  resize();

  // ---- Single Optimized Render Loop with FPS Cap & Background Tab Pause ----
  let elapsed = 0;
  let raf = 0;
  let hitFlash = 0;
  let shake = 0;
  let prevPhase = 0;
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

    // Water + god rays
    waterMat.uniforms.uTime.value = t;
    waterMat.uniforms.uCam.value.copy(camera.position);
    for (const rm of rayMats) rm.uniforms.uTime.value = t;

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

    draw();
  };

  const tick = (now: number) => {
    if (destroyed || paused) return;
    raf = requestAnimationFrame(tick);

    // Run natively at vsync for 60 FPS; only throttle for 30/45 FPS power-saving caps
    if (fpsCap < 60) {
      const minInterval = 1000 / fpsCap - 1.5;
      if (now - lastRenderMs < minInterval) return;
    }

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
      waveTex.dispose();
      refractRT.depthTexture?.dispose();
      refractRT.dispose();
      reflectRT.dispose();
      renderer.dispose();
    },
  };
}