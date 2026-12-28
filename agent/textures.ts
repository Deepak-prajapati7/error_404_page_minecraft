// Pixel-art textures + procedural PBR bump/roughness maps drawn in code.
// Every texture is generated deterministically from pixel rules and seeded RNG.

import * as THREE from "three";

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function rgb(hex: string): [number, number, number] {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

export function shade(hex: string, f: number): string {
  const [r, g, b] = rgb(hex);
  const c = (x: number) => Math.max(0, Math.min(255, Math.round(x * f)));
  return `rgb(${c(r)},${c(g)},${c(b)})`;
}

export function mix(a: string, b: string, t: number): string {
  const A = rgb(a);
  const B = rgb(b);
  const c = (i: number) => Math.round(A[i] + (B[i] - A[i]) * t);
  return `rgb(${c(0)},${c(1)},${c(2)})`;
}

type P = {
  c: CanvasRenderingContext2D;
  rnd: () => number;
  px: (x: number, y: number, col: string) => void;
  rect: (x: number, y: number, w: number, h: number, col: string) => void;
};

function makeCanvasTex(
  seed: number,
  w: number,
  h: number,
  draw: (p: P) => void,
  srgb = true,
): { tex: THREE.CanvasTexture; cv: HTMLCanvasElement } {
  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h;
  const c = cv.getContext("2d")!;
  const rnd = mulberry32(seed);
  const p: P = {
    c,
    rnd,
    px: (x, y, col) => {
      c.fillStyle = col;
      c.fillRect(((x % w) + w) % w, ((y % h) + h) % h, 1, 1);
    },
    rect: (x, y, rw, rh, col) => {
      c.fillStyle = col;
      c.fillRect(x, y, rw, rh);
    },
  };
  draw(p);
  const tex = new THREE.CanvasTexture(cv);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  return { tex, cv };
}

function makeTex(seed: number, w: number, h: number, draw: (p: P) => void): THREE.CanvasTexture {
  return makeCanvasTex(seed, w, h, draw, true).tex;
}

/**
 * Derive a matching pixel-art bump map from an existing 16x16 diffuse canvas.
 * Adds subtle block-edge mortar bevel so every voxel block catches rim light realistically.
 */
function makeBumpFromCanvas(src: HTMLCanvasElement, contrast = 1.4): THREE.CanvasTexture {
  const w = src.width;
  const h = src.height;
  const sCtx = src.getContext("2d")!;
  const data = sCtx.getImageData(0, 0, w, h).data;

  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h;
  const c = cv.getContext("2d")!;
  const out = c.createImageData(w, h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const lum = (data[idx] * 0.299 + data[idx + 1] * 0.587 + data[idx + 2] * 0.114);
      const v = 128 + (lum - 128) * contrast;
      const g = Math.max(0, Math.min(255, Math.round(v)));
      out.data[idx] = g;
      out.data[idx + 1] = g;
      out.data[idx + 2] = g;
      out.data[idx + 3] = 255;
    }
  }
  c.putImageData(out, 0, 0);
  const tex = new THREE.CanvasTexture(cv);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.colorSpace = THREE.NoColorSpace;
  return tex;
}

// ---- 16 x 16 block textures ----

const B = 16;

function noiseFill(p: P, base: string, amp: number) {
  for (let y = 0; y < B; y++) {
    for (let x = 0; x < B; x++) p.px(x, y, shade(base, 1 - amp / 2 + p.rnd() * amp));
  }
}

function drawStone(p: P) {
  noiseFill(p, "#7a7c82", 0.12);
  for (let i = 0; i < 10; i++) {
    const x = Math.floor(p.rnd() * 14);
    const y = Math.floor(p.rnd() * 14);
    p.rect(x, y, 2 + (p.rnd() < 0.35 ? 1 : 0), 2, shade("#7a7c82", 0.84 + p.rnd() * 0.1));
  }
  for (let i = 0; i < 18; i++) {
    p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), shade("#7a7c82", 0.68 + p.rnd() * 0.1));
  }
  for (let i = 0; i < 10; i++) {
    p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), shade("#7a7c82", 1.15 + p.rnd() * 0.08));
  }
}

function drawDeepslate(p: P) {
  noiseFill(p, "#464852", 0.12);
  for (let y = 0; y < B; y++) {
    for (let x = 0; x < B; x++) {
      if (p.rnd() < 0.25) {
        p.px(x, y, shade("#464852", 0.8 + p.rnd() * 0.34));
      }
    }
  }
  for (let i = 0; i < 10; i++) {
    const x = Math.floor(p.rnd() * 14);
    const y = Math.floor(p.rnd() * 15);
    p.rect(x, y, 2, 1, shade("#363842", 0.88 + p.rnd() * 0.16));
  }
  for (let i = 0; i < 8; i++) {
    p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), shade("#5e6270", 1.1));
  }
}

function drawTuff(p: P) {
  noiseFill(p, "#62656c", 0.14);
  for (let i = 0; i < 16; i++) {
    const x = Math.floor(p.rnd() * 15);
    const y = Math.floor(p.rnd() * 15);
    p.rect(x, y, 2, 2, shade("#62656c", 0.74 + p.rnd() * 0.48));
  }
  for (let i = 0; i < 24; i++) {
    p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), shade("#62656c", 0.6 + p.rnd() * 0.12));
  }
}

function drawDripstone(p: P) {
  noiseFill(p, "#85725f", 0.12);
  for (let x = 0; x < B; x += 2) {
    const f = 0.8 + p.rnd() * 0.34;
    for (let y = 0; y < B; y += 2) {
      if (p.rnd() < 0.82) p.rect(x, y, 2, 2, shade("#85725f", f * (0.9 + p.rnd() * 0.16)));
    }
  }
  for (let i = 0; i < 12; i++) p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), shade("#85725f", 0.58));
}

function drawMossTop(p: P) {
  noiseFill(p, "#558a34", 0.14);
  for (let i = 0; i < 16; i++) {
    const x = Math.floor(p.rnd() * 15);
    const y = Math.floor(p.rnd() * 15);
    p.rect(x, y, 2, 2, p.rnd() < 0.55 ? "#396422" : "#7cb448");
  }
  for (let i = 0; i < 18; i++) {
    p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), shade("#6fa33e", 0.78 + p.rnd() * 0.52));
  }
}

function drawMossSide(p: P) {
  noiseFill(p, "#6b543e", 0.15);
  for (let i = 0; i < 18; i++) {
    const x = Math.floor(p.rnd() * 15);
    const y = Math.floor(p.rnd() * 15);
    p.rect(x, y, 2, 2, shade("#6b543e", 0.74 + p.rnd() * 0.36));
  }
  for (let x = 0; x < B; x++) {
    const cap = 3 + Math.floor(p.rnd() * 4);
    for (let y = 0; y < cap; y++) {
      p.px(x, y, mix("#46792b", "#7cb548", p.rnd()));
    }
    p.px(x, cap, shade("#523923", 0.88));
    if (p.rnd() < 0.35) p.px(x, cap + 1, "#352619");
  }
}

function drawBedrock(p: P) {
  // Authentic high-contrast neutral-grey Minecraft bedrock pattern
  const pal = [
    "#141414",
    "#202020",
    "#2d2d2d",
    "#3c3c3c",
    "#4f4f4f",
    "#636363",
    "#7a7a7a",
    "#929292",
  ];
  for (let y = 0; y < B; y++) {
    for (let x = 0; x < B; x++) {
      // Slightly wider horizontal interlocking clusters like classic bedrock
      const cluster = p.rnd();
      const idx =
        cluster < 0.18 ? 0 :
        cluster < 0.36 ? 1 :
        cluster < 0.54 ? 2 :
        cluster < 0.70 ? 3 :
        cluster < 0.83 ? 4 :
        cluster < 0.92 ? 5 :
        cluster < 0.97 ? 6 : 7;
      p.px(x, y, pal[idx]);
    }
  }
  // Characteristic 2-3px horizontal dark crevices & bright grey ridges
  for (let i = 0; i < 22; i++) {
    const x = Math.floor(p.rnd() * 14);
    const y = Math.floor(p.rnd() * 16);
    const w = 2 + Math.floor(p.rnd() * 2);
    const c = p.rnd() < 0.55 ? pal[Math.floor(p.rnd() * 2)] : pal[5 + Math.floor(p.rnd() * 3)];
    p.rect(x, y, w, 1, c);
  }
}

function drawCalcite(p: P) {
  noiseFill(p, "#d8d3cb", 0.08);
  for (let i = 0; i < B; i++) {
    for (let k = 0; k < 2; k++) {
      const x = (i + k * 5) % B;
      const y = (i * 2 + k * 3) % B;
      p.px(x, y, p.rnd() < 0.5 ? "#bfbab0" : "#ece8e1");
    }
  }
}

function drawAmethystBlock(p: P) {
  noiseFill(p, "#7c4fd0", 0.14);
  for (let y = 0; y < B; y++) {
    for (let x = 0; x < B; x++) {
      const f = ((x - y + 64) >> 1) & 3;
      if (f === 0) p.px(x, y, shade("#ae7bf4", 0.85 + p.rnd() * 0.28));
      else if (f === 2) p.px(x, y, shade("#56319c", 0.85 + p.rnd() * 0.25));
    }
  }
  for (let i = 0; i < 10; i++) p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), "#e2cbff");
}

function drawCrystal(p: P) {
  noiseFill(p, "#b87cff", 0.16);
  for (let y = 0; y < B; y++) {
    for (let x = 0; x < B; x++) {
      if ((x + y) % 4 === 0) p.px(x, y, "#d9b8ff");
    }
  }
  for (let i = 0; i < 14; i++) p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), "#f1e3ff");
  for (let i = 0; i < 8; i++) p.px(Math.floor(p.rnd() * B), Math.floor(p.rnd() * B), "#8548d8");
}

function drawBasalt(p: P) {
  noiseFill(p, "#494a54", 0.14);
  for (let i = 0; i < 18; i++) {
    const x = Math.floor(p.rnd() * 15);
    const y = Math.floor(p.rnd() * 14);
    p.rect(x, y, 1, 2 + Math.floor(p.rnd() * 2), shade("#494a54", 0.78 + p.rnd() * 0.38));
  }
}

function drawGravel(p: P) {
  noiseFill(p, "#696a6e", 0.2);
  for (let i = 0; i < 28; i++) {
    const x = Math.floor(p.rnd() * 15);
    const y = Math.floor(p.rnd() * 15);
    p.rect(x, y, 1 + Math.floor(p.rnd() * 2), 1 + Math.floor(p.rnd() * 2), shade("#696a6e", 0.68 + p.rnd() * 0.64));
  }
}

function drawLanternGlass(p: P) {
  for (let y = 0; y < B; y++) {
    for (let x = 0; x < B; x++) {
      const edge = x === 0 || y === 0 || x === B - 1 || y === B - 1;
      const core = x >= 5 && x <= 10 && y >= 5 && y <= 10;
      const mid = x >= 3 && x <= 12 && y >= 3 && y <= 12;
      p.px(
        x,
        y,
        edge
          ? "#9e5312"
          : core
            ? mix("#fff0aa", "#ffffff", p.rnd())
            : mid
              ? mix("#ffc658", "#ffe488", p.rnd())
              : mix("#ff9922", "#ffb43e", p.rnd()),
      );
    }
  }
}

function drawSoulLanternGlass(p: P) {
  for (let y = 0; y < B; y++) {
    for (let x = 0; x < B; x++) {
      const edge = x === 0 || y === 0 || x === B - 1 || y === B - 1;
      const core = x >= 5 && x <= 10 && y >= 5 && y <= 10;
      const mid = x >= 3 && x <= 12 && y >= 3 && y <= 12;
      p.px(
        x,
        y,
        edge
          ? "#10687a"
          : core
            ? mix("#b8ffff", "#ffffff", p.rnd())
            : mid
              ? mix("#4ae8f8", "#8cf5ff", p.rnd())
              : mix("#18b8d6", "#2ed4ea", p.rnd()),
      );
    }
  }
}

function drawCopperLanternGlass(p: P) {
  for (let y = 0; y < B; y++) {
    for (let x = 0; x < B; x++) {
      const edge = x === 0 || y === 0 || x === B - 1 || y === B - 1;
      const core = x >= 5 && x <= 10 && y >= 5 && y <= 10;
      const mid = x >= 3 && x <= 12 && y >= 3 && y <= 12;
      p.px(
        x,
        y,
        edge
          ? "#3b8f74"
          : core
            ? mix("#ffe8a0", "#ffffff", p.rnd())
            : mid
              ? mix("#ffb34c", "#ffd67a", p.rnd())
              : mix("#e87b24", "#f59836", p.rnd()),
      );
    }
  }
}

// ---- Authentic 16x16 Minecraft-style Ore Patterns ----
// '.' = host stone/deepslate, 's' = recessed shadow, 'c' = dark ore,
// 'a' = mid ore, 'b' = bright ore, 'h' = specular highlight, 'x' = copper patina

type OrePal = { a: string; b: string; c: string; hl: string; extra?: string; deep?: boolean };

const ORE_PALS: Record<string, OrePal> = {
  coal: { a: "#1d1e22", b: "#2c2d33", c: "#101114", hl: "#4a4c54" },
  iron: { a: "#d4ab92", b: "#eccbb4", c: "#aa7c62", hl: "#fae5d4" },
  gold: { a: "#f2c92b", b: "#ffe55c", c: "#c99614", hl: "#fff7b8" },
  diamond: { a: "#2cded8", b: "#7dfcf6", c: "#189db8", hl: "#e2ffff", deep: true },
  redstone: { a: "#dc1616", b: "#ff4438", c: "#8f0c0c", hl: "#ff9b8e", deep: true },
  lapis: { a: "#2454c8", b: "#4278f0", c: "#173488", hl: "#8eb4ff" },
  emerald: { a: "#15d85b", b: "#55fa94", c: "#0b943c", hl: "#c8ffe0", deep: true },
  copper: { a: "#de6c34", b: "#f59156", c: "#a8461e", hl: "#ffc28e", extra: "#4aa67e" },
  gold_deep: { a: "#f2c92b", b: "#ffe55c", c: "#c99614", hl: "#fff7b8", deep: true },
  emerald_deep: { a: "#15d85b", b: "#55fa94", c: "#0b943c", hl: "#c8ffe0", deep: true },
};

const PAT_COAL = [
  "................",
  "..scc...........".slice(0, 16),
  "..cab..s........",
  "...cs..cab......",
  ".......cca..scc.",
  ".scc....s...cbh.",
  ".cahb.......ccs.",
  ".ccas..scc......",
  "..s....cah......",
  ".......ccs..scc.",
  "..scc.......cab.",
  "..cab..scc..ccs.",
  "...cs..cab......",
  ".......ccs......",
  "................",
  "................",
];

const PAT_IRON = [
  "................",
  "..ss.....scc....",
  ".caab...cabh....",
  ".cccs....ccs....",
  "................",
  "....scc....ss...",
  "...cabh...caab..",
  "...cccs....ccs..",
  "................",
  ".scc.....scc....",
  ".cabh...cabh....",
  ".cccs....ccs....",
  "................",
  "....ss.....scc..",
  "...caab...cabh..",
  "....ccs....ccs..",
];

const PAT_GOLD = [
  "................",
  "...scc..........",
  "..cabhs...scc...",
  "..cccs...cabh...",
  "..........ccs...",
  ".scc............",
  ".cabh....scc....",
  ".cccs...cabhs...",
  "........cccs....",
  "...scc..........",
  "..cabh....scc...",
  "..cccs...cabh...",
  "..........ccs...",
  ".....scc........",
  "....cabh........",
  ".....ccs........",
];

const PAT_DIAMOND = [
  "................",
  "...shb..........",
  "..cbac....shb...",
  "...cc....cbac...",
  "..........cc....",
  ".shb............",
  "cbac.....shb....",
  ".cc.....cbac....",
  ".........cc.....",
  "....shb.........",
  "...cbac....shb..",
  "....cc....cbac..",
  "...........cc...",
  "..shb...........",
  ".cbac...........",
  "..cc............",
];

const PAT_REDSTONE = [
  "................",
  "..s..sh.........",
  ".cab.ca...s.....",
  ".ccs..s..cbh....",
  "..........cc....",
  ".....sh.........",
  ".s..cba...scc...",
  "cbh..cs...cab...",
  ".cc........s....",
  "...s....sh......",
  "..cba..cbac.....",
  "..ccs...cs...s..",
  "............cbh.",
  "....scc......cc.",
  "...cabh.........",
  "....cs..........",
];

const PAT_LAPIS = [
  "................",
  "..sc............",
  ".cbh..sc........",
  ".cca..cb...sc...",
  "..s...ca..cbh...",
  "..........cc....",
  "....sc..........",
  "...cbh..sc......",
  "...cca..cb..sc..",
  ".........c..cbh.",
  ".sc..........c..",
  ".cbh...sc.......",
  ".cca...cb..sc...",
  "..s....ca..cbh..",
  "............c...",
  "................",
];

const PAT_EMERALD = [
  "................",
  "...sh...........",
  "..cbac..........",
  "..cabc...sh.....",
  "...cc...cbac....",
  "........cabc....",
  ".sh......cc.....",
  "cbac............",
  "cabc....sh......",
  ".cc....cbac.....",
  ".......cabc.....",
  "...sh...cc......",
  "..cbac..........",
  "..cabc...sh.....",
  "...cc...cbac....",
  ".........cc.....",
];

const PAT_COPPER = [
  "................",
  "..sxx...........",
  ".cabhs...sxx....",
  ".cccs...cabh....",
  "........ccxs....",
  "....sxx.........",
  "...cabx...sxx...",
  "...cccs..cabh...",
  ".........ccxs...",
  ".sxx............",
  "cabh....sxx.....",
  "ccxs...cabhs....",
  ".......cccs.....",
  "....sxx.........",
  "...cabh.........",
  "....ccs.........",
];

const PAT_MAP: Record<string, string[]> = {
  coal: PAT_COAL,
  iron: PAT_IRON,
  gold: PAT_GOLD,
  gold_deep: PAT_GOLD,
  diamond: PAT_DIAMOND,
  redstone: PAT_REDSTONE,
  lapis: PAT_LAPIS,
  emerald: PAT_EMERALD,
  emerald_deep: PAT_EMERALD,
  copper: PAT_COPPER,
};

function oreDrawer(name: string, pal: OrePal) {
  const pat = PAT_MAP[name] ?? PAT_GOLD;
  return (p: P) => {
    if (pal.deep) drawDeepslate(p);
    else drawStone(p);
    const shadowCol = shade(pal.deep ? "#43454e" : "#7a7c82", 0.56);
    for (let y = 0; y < B; y++) {
      const row = pat[y] ?? "";
      for (let x = 0; x < B; x++) {
        const ch = row[x] ?? ".";
        if (ch === ".") continue;
        if (ch === "s") p.px(x, y, shadowCol);
        else if (ch === "c") p.px(x, y, pal.c);
        else if (ch === "a") p.px(x, y, pal.a);
        else if (ch === "b") p.px(x, y, pal.b);
        else if (ch === "h") p.px(x, y, pal.hl);
        else if (ch === "x") p.px(x, y, pal.extra ?? pal.a);
      }
    }
  };
}

function oreGlowDrawer(name: string, pal: OrePal) {
  const pat = PAT_MAP[name] ?? PAT_GOLD;
  return (p: P) => {
    p.rect(0, 0, 16, 16, "#000000");
    if (name === "coal") return;
    for (let y = 0; y < B; y++) {
      const row = pat[y] ?? "";
      for (let x = 0; x < B; x++) {
        const ch = row[x] ?? ".";
        if (ch === "a") p.px(x, y, pal.a);
        else if (ch === "b" || ch === "h") p.px(x, y, pal.b);
      }
    }
  };
}

export type OreTextures = {
  name: string;
  map: THREE.CanvasTexture;
  glow: THREE.CanvasTexture;
  bump: THREE.CanvasTexture;
};

export type BlockTextureBundle = {
  maps: Record<string, THREE.CanvasTexture>;
  bumps: Record<string, THREE.CanvasTexture>;
  ores: OreTextures[];
};

export function createBlockTextures(): BlockTextureBundle {
  const defs: Array<[string, number, (p: P) => void, number]> = [
    ["stone0", 11, drawStone, 1.5],
    ["stone1", 12, drawStone, 1.5],
    ["stone2", 13, drawStone, 1.5],
    ["deep0", 21, drawDeepslate, 1.7],
    ["deep1", 22, drawDeepslate, 1.7],
    ["deep2", 23, drawDeepslate, 1.7],
    ["tuff0", 31, drawTuff, 1.6],
    ["tuff1", 32, drawTuff, 1.6],
    ["drip0", 41, drawDripstone, 1.6],
    ["moss0", 51, drawMossTop, 1.3],
    ["moss1", 52, drawMossTop, 1.3],
    ["moss2", 53, drawMossTop, 1.3],
    ["mossSide0", 61, drawMossSide, 1.5],
    ["mossSide1", 62, drawMossSide, 1.5],
    ["bedrock0", 71, drawBedrock, 2.0],
    ["bedrock1", 72, drawBedrock, 2.0],
    ["calcite0", 81, drawCalcite, 1.2],
    ["amethyst0", 91, drawAmethystBlock, 1.7],
    ["crystal0", 101, drawCrystal, 1.4],
    ["basalt0", 111, drawBasalt, 1.7],
    ["gravel0", 121, drawGravel, 1.7],
    ["lantern0", 131, drawLanternGlass, 0.8],
    ["soulLantern0", 132, drawSoulLanternGlass, 0.8],
    ["copperLantern0", 133, drawCopperLanternGlass, 0.8],
  ];

  const maps: Record<string, THREE.CanvasTexture> = {};
  const bumps: Record<string, THREE.CanvasTexture> = {};

  for (const [key, seed, fn, contrast] of defs) {
    const { tex, cv } = makeCanvasTex(seed, B, B, fn, true);
    maps[key] = tex;
    bumps[key] = makeBumpFromCanvas(cv, contrast);
  }

  const ores: OreTextures[] = Object.keys(ORE_PALS).map((name, i) => {
    const { tex, cv } = makeCanvasTex(200 + i * 7, B, B, oreDrawer(name, ORE_PALS[name]), true);
    const glow = makeTex(400 + i * 7, B, B, oreGlowDrawer(name, ORE_PALS[name]));
    const bump = makeBumpFromCanvas(cv, 1.65);
    return { name, map: tex, glow, bump };
  });

  return { maps, bumps, ores };
}

// ---- Steve skin textures ----

const HAIR = "#3f2714";
const HAIR_L = "#54351c";
const SKIN = "#cf9578";
const SKIN_D = "#b87f62";
const SKIN_DD = "#9c6850";
const SHIRT = "#00b0b2";
const SHIRT_L = "#19c4c4";
const SHIRT_D = "#009598";
const PANTS = "#3c3cb2";
const PANTS_D = "#2f2f94";
const SHOE = "#5c5c62";

function skinFill(p: P, w: number, h: number, base: string) {
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) p.px(x, y, shade(base, 0.94 + p.rnd() * 0.12));
  }
}

export function createPlayerTextures() {
  const FACE = [
    "HHHHHHHH",
    "HHHSSHHH",
    "HSSSSSSH",
    "SSSSSSSS",
    "SWPSSPWS",
    "SSSDDSSS",
    "SSBBBBSS",
    "SSSSSSSS",
  ];
  const face = makeTex(301, 8, 8, (p) => {
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const ch = FACE[y][x];
        const col =
          ch === "H" ? (p.rnd() < 0.55 ? HAIR_L : HAIR) :
          ch === "W" ? "#ffffff" :
          ch === "P" ? "#4f3e96" :
          ch === "D" ? SKIN_D :
          ch === "B" ? "#6e4331" :
          shade(SKIN, 0.95 + p.rnd() * 0.1);
        p.px(x, y, col);
      }
    }
  });
  const hair = makeTex(302, 8, 8, (p) => {
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) p.px(x, y, p.rnd() < 0.45 ? HAIR_L : shade(HAIR, 0.88 + p.rnd() * 0.24));
    }
  });
  const skin = makeTex(303, 8, 8, (p) => skinFill(p, 8, 8, SKIN));
  const shirt = makeTex(304, 8, 12, (p) => {
    for (let y = 0; y < 12; y++) {
      for (let x = 0; x < 8; x++) {
        p.px(x, y, p.rnd() < 0.32 ? SHIRT_L : p.rnd() < 0.78 ? SHIRT : SHIRT_D);
      }
    }
  });
  const arm = makeTex(305, 4, 12, (p) => {
    for (let y = 0; y < 12; y++) {
      for (let x = 0; x < 4; x++) {
        p.px(
          x,
          y,
          y < 4
            ? (p.rnd() < 0.35 ? SHIRT_L : SHIRT)
            : p.rnd() < 0.22
              ? SKIN_D
              : shade(SKIN, 0.95 + p.rnd() * 0.1),
        );
      }
    }
  });
  const leg = makeTex(306, 4, 12, (p) => {
    for (let y = 0; y < 12; y++) {
      for (let x = 0; x < 4; x++) {
        p.px(
          x,
          y,
          y >= 10
            ? shade(SHOE, 0.92 + p.rnd() * 0.18)
            : p.rnd() < 0.25
              ? PANTS_D
              : shade(PANTS, 0.95 + p.rnd() * 0.12),
        );
      }
    }
  });
  const leaf = makeTex(307, 8, 8, (p) => {
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) p.px(x, y, mix("#2b561f", "#80b848", p.rnd()));
    }
  });
  return { face, hair, skin, shirt, arm, leg, leaf, SKIN_DD };
}

// ---- Small helper textures ----

export function createGlowTexture(): THREE.CanvasTexture {
  const cv = document.createElement("canvas");
  cv.width = cv.height = 64;
  const c = cv.getContext("2d")!;
  const g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.28, "rgba(255,255,255,0.52)");
  g.addColorStop(0.65, "rgba(255,255,255,0.12)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  c.fillStyle = g;
  c.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function createSunTexture(): THREE.CanvasTexture {
  const cv = document.createElement("canvas");
  cv.width = cv.height = 128;
  const c = cv.getContext("2d")!;
  const g = c.createRadialGradient(64, 68, 4, 64, 68, 64);
  g.addColorStop(0, "rgba(255,254,244,1)");
  g.addColorStop(0.35, "rgba(255,244,210,0.88)");
  g.addColorStop(0.7, "rgba(255,228,170,0.32)");
  g.addColorStop(1, "rgba(255,220,150,0)");
  c.fillStyle = g;
  c.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function createCrackTexture(): THREE.CanvasTexture {
  const cv = document.createElement("canvas");
  cv.width = cv.height = 64;
  const c = cv.getContext("2d")!;
  const rnd = mulberry32(555);
  c.strokeStyle = "#040406";
  c.lineCap = "square";
  for (let i = 0; i < 12; i++) {
    let a = (i / 12) * Math.PI * 2 + rnd() * 0.4;
    let x = 32;
    let y = 32;
    c.lineWidth = 1.6 + rnd() * 2.4;
    c.beginPath();
    c.moveTo(x, y);
    const len = 3 + Math.floor(rnd() * 4);
    for (let s = 0; s < len; s++) {
      a += (rnd() - 0.5) * 0.9;
      x += Math.cos(a) * (5 + rnd() * 6);
      y += Math.sin(a) * (5 + rnd() * 6);
      c.lineTo(x, y);
    }
    c.stroke();
  }
  const g = c.createRadialGradient(32, 32, 0, 32, 32, 16);
  g.addColorStop(0, "rgba(255,140,40,0.65)");
  g.addColorStop(0.4, "rgba(8,6,5,0.8)");
  g.addColorStop(1, "rgba(5,5,7,0)");
  c.fillStyle = g;
  c.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
