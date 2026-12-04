/*
 * Halaman ramalan traffic + cuaca (mode replay) untuk CCTV TERUSAN BUAH BATU-JEMBATAN TOL 02
 * (/ramalan/buahbatu, templates/buahbatu.html).
 *
 * Data: /api/buahbatu/forecast/meta dan /api/buahbatu/forecast?asal=<ISO>, dibuat oleh
 * extractions/forecast/ekspor_app.py. Dua slider horizon (0..+360 menit, langkah 5):
 * - Terkunci: traffic dan cuaca selalu di horizon yang sama.
 * - Bebas: masing-masing slider punya horizon sendiri.
 * Dua minimap: kepadatan yang hanya menutupi badan Jalan Buah Batu (geometri OpenStreetMap, warna
 * menurut arus per arah pada rentang yang bisa diatur) dan lingkaran hujan 1 km di sekitar kamera.
 * Keduanya juga menandai CCTV lain dari katalog (data #bbfCameras di halaman).
 */
(function () {
  "use strict";

  const RAIN_RADIUS_M = 1000;
  const ROAD_URL = "/static/buahbatu_jalan.json";
  const RAIN_MAX = 5;            // mm/jam untuk cincin paling pekat
  const DIRS = ["menjauhi", "mendekati"];
  const DIR_KEY = { menjauhi: "away", mendekati: "towards" };
  const t = I18n.t;
  const dirLabel = (d) => t(DIR_KEY[d]);
  const DIR_COLOR = { menjauhi: "#2a78d6", mendekati: "#eb6834" };
  // warna heatmap dari batas bawah ke batas atas rentang: hijau, kuning, jingga, merah, merah tua
  const HEAT_COLORS = [[16, 185, 129], [250, 204, 21], [249, 115, 22], [220, 38, 38], [112, 16, 48]];
  const HEAT_STEP = 100;         // kend/jam, pembulatan rentang otomatis
  const HEAT_MIN_SPAN = 100;
  // kunci publik CARTO yang sama dengan peta utama
  const CARTO_KEY = "cb1_2ew3_1_dbbdad4a42a2c9c38df8da88";
  const TILE_STYLE = {
    dark: `https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json?key=${CARTO_KEY}`,
    light: `https://basemaps.cartocdn.com/gl/positron-gl-style/style.json?key=${CARTO_KEY}`,
  };
  const HEAT_GRADIENT = `linear-gradient(90deg,${HEAT_COLORS.map((c) => `rgb(${c.join(",")})`).join(",")})`;

  const state = {
    meta: null,
    data: null,
    road: null,
    mode: "terkunci",
    trafficSource: "hybrid",
    hTraffic: 0,
    hWeather: 0,
    heat: { auto: true, min: 0, max: 6000 },   // rentang warna heatmap, kend/jam
    himawari: {
      data: null,
      boundary: null,
      model: "xgboost",
      modelHorizon: "auto",
      sourceMode: "hybrid",
      origin: "realtime",
      mode: "tbb",
      unit: (() => { try { return localStorage.getItem("tenkou-temp-unit") === "K" ? "K" : "C"; } catch (e) { return "C"; } })(),
      autoRange: true,
      minK: 195,
      maxK: 290,
      opacity: 0.72,
      maskCanvas: null,
      maskKey: "",
    },
    maps: { road: null, rain: null },   // { map, tiles, layer }
    charts: { traffic: null, rain: null },
  };

  // ---------------------------------------------------------------- util
  const $ = (sel) => document.querySelector(sel);
  const otherCameras = JSON.parse($("#bbfCameras").textContent);
  const fmtInt = (v) => (v === null || v === undefined || Number.isNaN(v) ? "-" : Math.round(v).toLocaleString(I18n.locale));
  const fmt1 = (v) => (v === null || v === undefined || Number.isNaN(v) ? "-" : v.toLocaleString(I18n.locale, { maximumFractionDigits: 1, minimumFractionDigits: 1 }));
  const fmtTempVal = (k, digits = 1) => {
    if (k === null || k === undefined || Number.isNaN(k)) return "-";
    const val = state.himawari.unit === "C" ? (k - 273.15) : k;
    return val.toLocaleString(I18n.locale, { maximumFractionDigits: digits, minimumFractionDigits: digits });
  };
  const tempUnitLabel = () => (state.himawari.unit === "C" ? "°C" : "K");
  const cssVar = (name, fallback) => (getComputedStyle(document.documentElement).getPropertyValue(name) || "").trim() || fallback;

  function horizonMinutes(h) {
    if (state.data && state.data.horizons_min && state.data.horizons_min[h] !== undefined) {
      return state.data.horizons_min[h];
    }
    return h * (state.meta ? state.meta.langkah_menit : 5);
  }

  function maxHorizonIndex() {
    if (state.data && state.data.horizons_min && state.data.horizons_min.length) {
      return state.data.horizons_min.length - 1;
    }
    return state.meta ? state.meta.h_max : 72;
  }

  function timeAt(h) {
    const t0 = new Date(state.data.asal);
    return new Date(t0.getTime() + horizonMinutes(h) * 60000);
  }

  function hhmm(d) {
    // waktu WIB (UTC+7) tanpa bergantung pada zona waktu browser
    const w = new Date(d.getTime() + 7 * 3600000);
    const sep = I18n.lang === "id" ? "." : ":";
    return `${String(w.getUTCHours()).padStart(2, "0")}${sep}${String(w.getUTCMinutes()).padStart(2, "0")}`;
  }

  function dayLabel(iso) {
    return new Date(iso).toLocaleDateString(I18n.locale, { weekday: "short", day: "numeric", month: "short", timeZone: "Asia/Jakarta" });
  }

  function seriAt(key, h) {
    if (h > (state.meta ? state.meta.h_max : 72)) return null;
    const arr = state.data.seri[key] || [];
    const v = arr[state.data.offset_asal + h];
    return v === undefined ? null : v;
  }

  function trafficAt(dir, key, h) {
    if (h === 0) return seriAt(`${key}_${dir}`, 0);
    const p = state.data.pred[dir][key];
    return p ? p[h - 1] : null;
  }

  function condition(dj) {
    if (dj === null || Number.isNaN(dj)) return { cls: "", text: "-" };
    if (dj >= state.meta.dj_macet) return { cls: "macet", text: t("jammed") };
    if (dj >= state.meta.dj_padat) return { cls: "padat", text: t("dense") };
    return { cls: "lancar", text: t("smooth") };
  }

  function djAt(dir, h) {
    const smp = trafficAt(dir, "smp", h);
    return smp === null ? null : smp / state.meta.kapasitas_smp_jam;
  }

  function rainClass(mm) {
    if (mm === null) return "-";
    if (mm < 0.1) return t("noRain");
    if (mm < 2.5) return t("lightRain");
    if (mm < 7.6) return t("moderateRain");
    return t("heavyRain");
  }

  // posisi arus di dalam rentang heatmap, 0..1 (di luar rentang dijepit ke ujungnya)
  function heatPos(flow) {
    const { min, max } = state.heat;
    return Math.max(0, Math.min(1, (flow - min) / (max - min)));
  }

  function heatColor(t) {
    const x = t * (HEAT_COLORS.length - 1);
    const i = Math.min(Math.floor(x), HEAT_COLORS.length - 2);
    return HEAT_COLORS[i].map((c, k) => Math.round(c + (HEAT_COLORS[i + 1][k] - c) * (x - i)));
  }

  // rentang otomatis: arus terkecil dan terbesar dua arah sepanjang horizon dari waktu acuan ini
  function autoRange() {
    const maxIdx = maxHorizonIndex();
    const values = DIRS.flatMap((d) => Array.from({ length: maxIdx + 1 }, (_, h) => trafficAt(d, "flow", h)))
      .filter((v) => v !== null && !Number.isNaN(v));
    if (!values.length) return;
    const min = Math.floor(Math.min(...values) / HEAT_STEP) * HEAT_STEP;
    const max = Math.ceil(Math.max(...values) / HEAT_STEP) * HEAT_STEP;
    state.heat.min = min;
    state.heat.max = Math.max(max, min + HEAT_MIN_SPAN);
  }

  // isi kotak angka dan legenda; kotak yang sedang diketik tidak ditimpa
  function renderHeatControls() {
    if (!state.data) return;
    ["min", "max"].forEach((k) => {
      const input = $(`#bbfHeat_${k}`);
      if (document.activeElement !== input) input.value = state.heat[k];
    });
    $("#bbfHeatAuto").setAttribute("aria-pressed", String(state.heat.auto));
    const { min, max } = state.heat;
    $("#bbfLegendTicks").innerHTML = [0, 0.5, 1].map((t) => `<span>${fmtInt(min + (max - min) * t)}</span>`).join("");
    $("#bbfLegendMarks").innerHTML = DIRS.map((d) => {
      const flow = trafficAt(d, "flow", state.hTraffic);
      if (flow === null) return "";
      const out = flow < min ? t("belowRange") : flow > max ? t("aboveRange") : "";
      return `<span class="bbf-mark" style="left:${(heatPos(flow) * 100).toFixed(1)}%" ` +
        `title="${dirLabel(d)}: ${fmtInt(flow)} ${t("vehUnit")}${out}">${d === "menjauhi" ? "▼" : "▽"}</span>`;
    }).join("");
  }

  function setHeatRange() {
    const min = parseFloat($("#bbfHeat_min").value);
    const max = parseFloat($("#bbfHeat_max").value);
    const valid = Number.isFinite(min) && Number.isFinite(max) && min >= 0 && max - min >= HEAT_MIN_SPAN;
    $("#bbfHeatError").textContent = valid ? "" : t("heatError", { n: HEAT_MIN_SPAN });
    if (!valid) return;
    state.heat = { auto: false, min, max };
    renderHeatControls();
    renderLayers();
  }

  // ---------------------------------------------------------------- layer peta
  function setGradient(svg, id, stops) {
    let defs = svg.querySelector("defs#bbf-defs");
    if (!defs) {
      defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
      defs.setAttribute("id", "bbf-defs");
      svg.insertBefore(defs, svg.firstChild);
    }
    let g = defs.querySelector(`#${id}`);
    if (!g) {
      g = document.createElementNS("http://www.w3.org/2000/svg", "radialGradient");
      g.setAttribute("id", id);
      defs.appendChild(g);
    }
    g.innerHTML = stops.map(([off, color, op]) => `<stop offset="${off}" stop-color="${color}" stop-opacity="${op}"/>`).join("");
  }

  // poligon selebar `width` meter di sekeliling garis tengah jalan, supaya warna hanya menutupi badan jalan
  function roadPolygon(coords, width) {
    const mLat = 110574, mLon = 111320 * Math.cos((coords[0][0] * Math.PI) / 180);
    const pts = coords.map(([lat, lon]) => [lon * mLon, lat * mLat]);
    const normals = pts.slice(1).map((p, i) => {
      const dx = p[0] - pts[i][0], dy = p[1] - pts[i][1], len = Math.hypot(dx, dy) || 1;
      return [-dy / len, dx / len];
    });
    const side = (sign) => pts.map((p, i) => {
      const a = normals[Math.max(i - 1, 0)], b = normals[Math.min(i, normals.length - 1)];
      let nx = a[0] + b[0], ny = a[1] + b[1];
      const len = Math.hypot(nx, ny) || 1;
      nx /= len;
      ny /= len;
      return [(p[1] + (sign * ny * width) / 2) / mLat, (p[0] + (sign * nx * width) / 2) / mLon];
    });
    return side(1).concat(side(-1).reverse());
  }

  const cameraPoint = () => L.latLng(state.meta.kamera.lat, state.meta.kamera.lon);
  const theme = () => (document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark");

  function makeTiles(map) {
    return L.maplibreGL({
      style: TILE_STYLE[theme()],
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
    }).addTo(map);
  }

  function makeMap(id) {
    // roda gulir dimatikan agar halaman tetap bisa digulir; zoom lewat tombol + / -
    const map = L.map(id, { scrollWheelZoom: false, zoomSnap: 0.25 }).setView(cameraPoint(), 16);
    // pane sendiri: titik CCTV tetap di atas warna jalan, dan kamera TOL 02 di atas titik lain
    map.createPane("bbfOthers").style.zIndex = 410;
    map.createPane("bbfCamera").style.zIndex = 420;
    addOtherCameras(map);
    return { map, tiles: makeTiles(map), layer: L.layerGroup().addTo(map) };
  }

  // cukup dipasang sekali: posisinya tidak berubah mengikuti slider
  function addOtherCameras(map) {
    const renderer = L.svg({ pane: "bbfOthers" });
    // beberapa kamera tercatat di koordinat yang sama: satu titik, semua namanya
    const spots = new Map();
    otherCameras.forEach((c) => {
      const key = `${c.lat},${c.lng}`;
      if (!spots.has(key)) spots.set(key, []);
      spots.get(key).push(c);
    });
    spots.forEach((cams) => {
      const names = document.createElement("span");
      names.style.whiteSpace = "pre-line";
      names.textContent = cams.map((c) => c.name).join("\n");
      L.circleMarker([cams[0].lat, cams[0].lng], {
        pane: "bbfOthers", renderer, radius: 4.5, weight: 1.5, fillOpacity: 1, className: "bbf-other-cam",
      }).bindTooltip(names).addTo(map);
    });
  }

  function addCamera(target) {
    L.circleMarker(cameraPoint(), {
      pane: "bbfCamera", radius: 6, color: cssVar("--text-strong", "#fff"), weight: 1.5, fillOpacity: 1,
      fillColor: cssVar("--accent", "#38bdf8"),
    }).bindTooltip(t("camera")).addTo(target.layer);
  }

  // ---------------------------------------------------------------- himawari helpers
  const HIMAWARI_RAMP = [
    [0.00, [48, 18, 59]],
    [0.20, [40, 127, 238]],
    [0.42, [34, 211, 238]],
    [0.62, [163, 230, 53]],
    [0.82, [251, 146, 60]],
    [1.00, [185, 28, 28]],
  ];
  const HIMAWARI_GRADIENT = "linear-gradient(90deg,#30123B 0%,#287FEE 20%,#22D3EE 42%,#A3E635 62%,#FB923C 82%,#B91C1C 100%)";

  function himawariIndex(h) {
    const hw = state.himawari.data;
    if (!hw || !hw.tbb_frames || !hw.tbb_frames.length) return 0;
    const mins = horizonMinutes(h);
    const arr = hw.horizons_min || [];
    if (!arr.length) return Math.min(hw.tbb_frames.length - 1, Math.max(0, Math.round(mins / 10)));
    let bestIdx = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < arr.length; i++) {
      const diff = Math.abs(arr[i] - mins);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function sampleHimawariPoint(frameIdx, lat, lng) {
    const hw = state.himawari.data;
    if (!hw || !hw.tbb_frames || !hw.tbb_frames[frameIdx]) return null;
    const rows = hw.rows, cols = hw.cols, bb = hw.bbox;
    const gy = Math.max(0, Math.min(rows - 1, ((bb.north - lat) / Math.max(1e-6, bb.north - bb.south)) * (rows - 1)));
    const gx = Math.max(0, Math.min(cols - 1, ((lng - bb.west) / Math.max(1e-6, bb.east - bb.west)) * (cols - 1)));
    const r0 = Math.floor(gy), r1 = Math.min(rows - 1, r0 + 1), fy = gy - r0;
    const c0 = Math.floor(gx), c1 = Math.min(cols - 1, c0 + 1), fx = gx - c0;
    const vals = hw.tbb_frames[frameIdx];
    const v00 = vals[r0 * cols + c0], v01 = vals[r0 * cols + c1];
    const v10 = vals[r1 * cols + c0], v11 = vals[r1 * cols + c1];
    return (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
  }

  function _hexToRgb(hex) {
    const c = hex.replace("#", "");
    return [parseInt(c.slice(0, 2), 16), parseInt(c.slice(2, 4), 16), parseInt(c.slice(4, 6), 16)];
  }

  function _mercatorY(lat) {
    return Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
  }

  function _sampleRamp(t) {
    const cl = Math.max(0, Math.min(1, t));
    for (let i = 0; i < HIMAWARI_RAMP.length - 1; i++) {
      const [t0, c0] = HIMAWARI_RAMP[i], [t1, c1] = HIMAWARI_RAMP[i + 1];
      if (cl <= t1 || i === HIMAWARI_RAMP.length - 2) {
        const u = t1 === t0 ? 0 : (cl - t0) / (t1 - t0);
        return [
          Math.round(c0[0] + (c1[0] - c0[0]) * u),
          Math.round(c0[1] + (c1[1] - c0[1]) * u),
          Math.round(c0[2] + (c1[2] - c0[2]) * u),
        ];
      }
    }
    return HIMAWARI_RAMP[HIMAWARI_RAMP.length - 1][1];
  }

  function _classifyKelvin(val, bins) {
    for (let i = 0; i < bins.length; i++) {
      if (val < bins[i]) return i;
    }
    return bins.length;
  }

  function _himawariRange(frameIdx) {
    const hw = state.himawari.data;
    if (state.himawari.autoRange && hw && hw.summaries && hw.summaries[frameIdx]) {
      const s = hw.summaries[frameIdx];
      const lo = Math.max(180, Math.floor(s.min_tbb_k - 1));
      const hi = Math.min(315, Math.max(lo + 2, Math.ceil(s.max_tbb_k + 1)));
      return [lo, hi];
    }
    return [state.himawari.minK, Math.max(state.himawari.minK + 2, state.himawari.maxK)];
  }

  function _getHimawariMask(width, height, bounds) {
    const south = bounds[0][0], west = bounds[0][1];
    const north = bounds[1][0], east = bounds[1][1];
    const bnd = state.himawari.boundary;
    const key = `${width}x${height}|${south.toFixed(5)},${west.toFixed(5)},${north.toFixed(5)},${east.toFixed(5)}|${bnd ? "geo" : "none"}`;
    if (state.himawari.maskCanvas && state.himawari.maskKey === key) return state.himawari.maskCanvas;

    const mask = document.createElement("canvas");
    mask.width = width;
    mask.height = height;
    const mctx = mask.getContext("2d");
    const yNorth = _mercatorY(north), ySouth = _mercatorY(south);
    const project = (lng, lat) => [
      ((lng - west) / (east - west)) * width,
      ((yNorth - _mercatorY(lat)) / (yNorth - ySouth)) * height,
    ];

    if (bnd && (bnd.features || []).length) {
      mctx.filter = "blur(3.5px)";
      mctx.fillStyle = "#ffffff";
      const drawRings = (rings) => {
        mctx.beginPath();
        rings.forEach((ring) => {
          ring.forEach((pt, idx) => {
            const [px, py] = project(pt[0], pt[1]);
            if (idx === 0) mctx.moveTo(px, py);
            else mctx.lineTo(px, py);
          });
          mctx.closePath();
        });
        mctx.fill("evenodd");
      };
      bnd.features.forEach((feat) => {
        const g = feat && feat.geometry;
        if (!g) return;
        if (g.type === "Polygon") drawRings(g.coordinates);
        else if (g.type === "MultiPolygon") g.coordinates.forEach(drawRings);
      });
      mctx.filter = "none";
    } else {
      const grad = mctx.createRadialGradient(width / 2, height / 2, Math.min(width, height) * 0.25, width / 2, height / 2, Math.max(width, height) * 0.5);
      grad.addColorStop(0, "rgba(255,255,255,1)");
      grad.addColorStop(1, "rgba(255,255,255,0)");
      mctx.fillStyle = grad;
      mctx.fillRect(0, 0, width, height);
    }

    state.himawari.maskCanvas = mask;
    state.himawari.maskKey = key;
    return mask;
  }

  function buildHimawariOverlayUrl(frameIdx) {
    const hw = state.himawari.data;
    const tbbVals = hw.tbb_frames[frameIdx];
    const rows = hw.rows, cols = hw.cols, step = hw.step_deg, bb = hw.bbox;
    const bounds = [[bb.south - step / 2, bb.west - step / 2], [bb.north + step / 2, bb.east + step / 2]];
    const W = 480, H = 320;
    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(W, H);

    const cloudPalette = (hw.cloud_colors || []).map(_hexToRgb);
    const riskPalette = (hw.risk_colors || []).map(_hexToRgb);
    const cloudBins = hw.cloud_bins || [220, 260];
    const riskBins = hw.risk_bins || [240, 265];
    const [rangeMin, rangeMax] = _himawariRange(frameIdx);
    const yNorth = _mercatorY(bounds[1][0]), ySouth = _mercatorY(bounds[0][0]);

    for (let py = 0; py < H; py++) {
      const mercY = yNorth - (py / (H - 1)) * (yNorth - ySouth);
      const lat = (2 * Math.atan(Math.exp(mercY)) - Math.PI / 2) * (180 / Math.PI);
      const gy = Math.max(0, Math.min(rows - 1, ((bb.north - lat) / Math.max(1e-6, bb.north - bb.south)) * (rows - 1)));
      const r0 = Math.floor(gy), r1 = Math.min(rows - 1, r0 + 1), fy = gy - r0;

      for (let px = 0; px < W; px++) {
        const lon = bounds[0][1] + (px / (W - 1)) * (bounds[1][1] - bounds[0][1]);
        const gx = Math.max(0, Math.min(cols - 1, ((lon - bb.west) / Math.max(1e-6, bb.east - bb.west)) * (cols - 1)));
        const c0 = Math.floor(gx), c1 = Math.min(cols - 1, c0 + 1), fx = gx - c0;

        const v00 = tbbVals[r0 * cols + c0], v01 = tbbVals[r0 * cols + c1];
        const v10 = tbbVals[r1 * cols + c0], v11 = tbbVals[r1 * cols + c1];
        const tbb = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;

        let rgb;
        if (state.himawari.mode === "cloud") {
          rgb = cloudPalette[_classifyKelvin(tbb, cloudBins)] || [106, 114, 125];
        } else if (state.himawari.mode === "risk") {
          rgb = riskPalette[_classifyKelvin(tbb, riskBins)] || [33, 124, 0];
        } else {
          rgb = _sampleRamp((tbb - rangeMin) / Math.max(1, rangeMax - rangeMin));
        }

        const o = (py * W + px) * 4;
        img.data[o] = rgb[0];
        img.data[o + 1] = rgb[1];
        img.data[o + 2] = rgb[2];
        img.data[o + 3] = 255;
      }
    }

    ctx.putImageData(img, 0, 0);
    ctx.globalCompositeOperation = "destination-in";
    ctx.drawImage(_getHimawariMask(W, H, bounds), 0, 0);
    ctx.globalCompositeOperation = "source-over";
    return canvas.toDataURL("image/png");
  }

  function renderRain() {
    const target = state.maps.rain;
    target.layer.clearLayers();
    const hw = state.himawari.data;
    if (hw && hw.tbb_frames && hw.tbb_frames.length) {
      const fIdx = himawariIndex(state.hWeather);
      const step = hw.step_deg, bb = hw.bbox;
      const bounds = [[bb.south - step / 2, bb.west - step / 2], [bb.north + step / 2, bb.east + step / 2]];
      L.imageOverlay(buildHimawariOverlayUrl(fIdx), bounds, {
        opacity: state.himawari.opacity,
        interactive: false,
      }).addTo(target.layer);
      if (state.himawari.boundary) {
        L.geoJSON(state.himawari.boundary, {
          interactive: false,
          style: { color: "rgba(224, 242, 254, 0.42)", weight: 1.0, lineJoin: "round", lineCap: "round", smoothFactor: 1.5, fillOpacity: 0 },
        }).addTo(target.layer);
      }
      addCamera(target);
      return;
    }

    const rain = seriAt("hujan", state.hWeather);
    if (rain !== null) {
      const wet = rain >= 0.1;
      const disk = L.circle(cameraPoint(), {
        radius: RAIN_RADIUS_M, interactive: false,
        color: "#60a5fa", weight: 1.5, opacity: 0.8, dashArray: wet ? null : "6 6", fillOpacity: wet ? 1 : 0,
      }).addTo(target.layer);
      const svg = disk._path && disk._path.ownerSVGElement;
      if (svg && wet) {
        const a = 0.14 + 0.36 * Math.min(1, rain / RAIN_MAX);
        setGradient(svg, "bbf-rain-grad", [["0%", "#2563eb", a], ["75%", "#2563eb", a * 0.85], ["100%", "#60a5fa", a * 0.25]]);
        disk._path.setAttribute("fill", "url(#bbf-rain-grad)");
      }
    }
    addCamera(target);
  }

  function renderRoad() {
    const target = state.maps.road;
    target.layer.clearLayers();
    (state.road ? state.road.ruas : []).forEach((r) => {
      // ruas dua arah di simpang memakai arah yang lebih padat
      const flows = r.arah.map((d) => trafficAt(d, "flow", state.hTraffic)).filter((v) => v !== null);
      if (!flows.length) return;
      const pos = heatPos(Math.max(...flows));
      const color = `rgb(${heatColor(pos).join(",")})`;
      const heat = 0.75 + 0.25 * pos;
      const rows = r.arah.map((d) => `${dirLabel(d)}: ${fmtInt(trafficAt(d, "flow", state.hTraffic))} ${t("vehUnit")} · ${condition(djAt(d, state.hTraffic)).text}`);
      // tiga pita bertumpuk: tepi tipis, tengah pekat
      [[1, 0.45], [0.68, 0.4], [0.34, 0.5]].forEach(([part, alpha], i) => {
        const poly = L.polygon(roadPolygon(r.koordinat, r.lebar_m * part), {
          stroke: false, fillColor: color, fillOpacity: alpha * heat, interactive: i === 0,
        }).addTo(target.layer);
        if (i === 0) poly.bindTooltip(`+${horizonMinutes(state.hTraffic)} ${t("minutes")}<br>${rows.join("<br>")}`, { sticky: true });
      });
    });
    addCamera(target);
  }

  function renderLayers() {
    if (!state.data) return;
    renderRoad();
    renderRain();
  }

  // pas-kan minimap ke badan jalan atau ke seluruh area cuaca
  function focusMap(name) {
    const { map } = state.maps[name];
    let bounds;
    if (name === "road" && state.road) {
      bounds = L.latLngBounds(state.road.ruas.flatMap((r) => r.koordinat));
    } else if (name === "rain" && state.himawari.data) {
      const bb = state.himawari.data.bbox;
      bounds = L.latLngBounds([bb.south, bb.west], [bb.north, bb.east]);
    } else {
      bounds = cameraPoint().toBounds(RAIN_RADIUS_M * 2);
    }
    map.invalidateSize();
    map.fitBounds(bounds, { padding: [16, 16], animate: false });
  }

  // ---------------------------------------------------------------- grafik
  function chartColors() {
    return { grid: cssVar("--chart-grid", "rgba(30,41,59,0.5)"), text: cssVar("--muted", "#64748b") };
  }

  function buildCharts() {
    const { grid, text } = chartColors();
    const H = maxHorizonIndex();
    const labels = Array.from({ length: H + 1 }, (_, h) => {
      const mins = horizonMinutes(h);
      const d = timeAt(h);
      return mins >= 720 ? `${dayLabel(d.toISOString())} ${hhmm(d)}` : hhmm(d);
    });
    const common = {
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: grid }, ticks: { color: text, maxTicksLimit: 7, font: { size: 10 } } },
        y: { grid: { color: grid }, ticks: { color: text, maxTicksLimit: 4, font: { size: 10 } }, beginAtZero: true },
      },
    };
    Object.values(state.charts).forEach((c) => c && c.destroy());

    const datasets = [];
    DIRS.forEach((d) => {
      datasets.push({
        label: t("seriesForecast", { dir: dirLabel(d) }), data: Array.from({ length: H + 1 }, (_, h) => trafficAt(d, "flow", h)),
        borderColor: DIR_COLOR[d], backgroundColor: DIR_COLOR[d], borderWidth: 2, pointRadius: 0, tension: 0.25, spanGaps: true,
      });
      datasets.push({
        label: t("seriesActual", { dir: dirLabel(d) }), data: Array.from({ length: H + 1 }, (_, h) => seriAt(`flow_${d}`, h)),
        borderColor: DIR_COLOR[d], backgroundColor: DIR_COLOR[d], showLine: false, pointRadius: 1.8, pointStyle: "circle",
      });
    });
    state.charts.traffic = new Chart($("#bbfTrafficChart"), {
      type: "line", data: { labels, datasets },
      options: {
        ...common,
        plugins: {
          legend: { display: true, position: "bottom", labels: { color: text, boxWidth: 8, boxHeight: 8, font: { size: 10 }, filter: (i) => i.datasetIndex % 2 === 0 } },   // hanya garis ramalan
          tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${fmtInt(c.parsed.y)} ${t("vehUnit")}` } },
        },
      },
      plugins: [markerPlugin(() => state.hTraffic)],
    });

    if (state.himawari.data) {
      const hwLabels = Array.from({ length: H + 1 }, (_, h) => {
        const mins = horizonMinutes(h);
        return mins >= 120 ? `+${Math.round(mins / 60)} ${t("hoursUnit")}` : `+${mins} ${t("minutes")}`;
      });
      const uLbl = tempUnitLabel();
      state.charts.rain = new Chart($("#bbfRainChart"), {
        type: "line",
        data: {
          labels: hwLabels,
          datasets: [{
            label: `${t("himawariTbbSeries")} (${uLbl})`,
            data: Array.from({ length: H + 1 }, (_, h) => {
              const v = sampleHimawariPoint(himawariIndex(h), state.meta.kamera.lat, state.meta.kamera.lon);
              if (v === null) return null;
              const converted = state.himawari.unit === "C" ? (v - 273.15) : v;
              return Number(converted.toFixed(2));
            }),
            borderColor: "#38bdf8",
            backgroundColor: "rgba(56, 189, 248, 0.18)",
            borderWidth: 2,
            pointRadius: 0,
            fill: true,
            tension: 0.25,
          }],
        },
        options: {
          ...common,
          scales: {
            ...common.scales,
            y: { grid: { color: grid }, ticks: { color: text, maxTicksLimit: 4, font: { size: 10 } }, beginAtZero: false },
          },
          plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${t("himawariTbb")}: ${fmt1(c.parsed.y)} ${uLbl}` } } },
        },
        plugins: [markerPlugin(() => state.hWeather)],
      });
    } else {
      state.charts.rain = new Chart($("#bbfRainChart"), {
        type: "bar",
        data: { labels, datasets: [{ label: t("rainSeries"), data: Array.from({ length: H + 1 }, (_, h) => seriAt("hujan", h)), backgroundColor: "#2563eb", borderRadius: 1, barPercentage: 1, categoryPercentage: 0.9 }] },
        options: {
          ...common,
          scales: { ...common.scales, y: { ...common.scales.y, suggestedMax: 1 } },
          plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${t("rain")}: ${fmt1(c.parsed.y)} ${t("rainUnit")}` } } },
        },
        plugins: [markerPlugin(() => state.hWeather)],
      });
    }
  }

  // garis vertikal di posisi slider
  function markerPlugin(getH) {
    return {
      id: "bbfMarker",
      afterDatasetsDraw(chart) {
        const x = chart.scales.x.getPixelForValue(getH());
        const { top, bottom } = chart.chartArea;
        const ctx = chart.ctx;
        ctx.save();
        ctx.strokeStyle = cssVar("--text-strong", "#f8fafc");
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.moveTo(x, top);
        ctx.lineTo(x, bottom);
        ctx.stroke();
        ctx.restore();
      },
    };
  }

  // ---------------------------------------------------------------- halaman
  function originOptions() {
    const byDay = {};
    state.meta.asal.forEach((o) => { (byDay[dayLabel(o.t)] = byDay[dayLabel(o.t)] || []).push(o); });
    const rt = `<option value="realtime">${t("realtimeOption")}</option>`;
    return rt + Object.entries(byDay).map(([day, list]) =>
      `<optgroup label="${day}">${list.map((o) => `<option value="${o.t}">${day} ${hhmm(new Date(o.t))}</option>`).join("")}</optgroup>`
    ).join("");
  }

  function cardsTraffic(h) {
    const isRt = state.data && state.data.data_mode === "realtime_dummy";
    const tier = (state.data && state.data.source_tiers && state.data.source_tiers[h]) || (h === 0 ? "observed" : "forecast_lgbm");
    const parts = DIRS.map((d) => {
      const pred = trafficAt(d, "flow", h);
      const act = h > 0 ? seriAt(`flow_${d}`, h) : null;
      const dj = djAt(d, h);
      const c = condition(dj);
      let sub = t("observed");
      if (h > 0 && act !== null && pred !== null) {
        const diff = Math.round(pred - act);
        sub = t("actualDiff", { actual: fmtInt(act), diff: `${diff > 0 ? "+" : ""}${fmtInt(diff)}` });
      } else if (tier === "historical_3d") {
        sub = t("trafficHist3d");
      } else if (tier === "forecast_1d") {
        sub = t("trafficFcst1d");
      } else if (h > 0 && isRt) {
        sub = t("realtimeForecastSub");
      } else if (h > 0) {
        sub = t(seriAt("ulang", h) ? "replayed" : "notRecorded");
      }
      return `<div class="bbf-card"><div class="k">${t(d === "menjauhi" ? "flowAway" : "flowTowards")}</div>
        <div class="v">${fmtInt(pred)}<span class="u">${t("vehUnit")}</span></div>
        <div class="s">${sub}</div>
        <div class="bbf-cond ${c.cls}" title="${t("djTitle")}">${c.text} · ${t("dj")} ${dj === null ? "-" : dj.toFixed(2)}</div></div>`;
    });
    const smp = DIRS.map((d) => trafficAt(d, "smp", h));
    const mae = (h > 0 && h <= state.meta.mae_flow_per_h.length) ? state.meta.mae_flow_per_h[h - 1] : null;
    parts.push(`<div class="bbf-card"><div class="k">${t("pcuTotal")}</div><div class="v">${fmtInt(smp.every((v) => v !== null) ? smp[0] + smp[1] : null)}<span class="u">${t("pcuUnit")}</span></div><div class="s">${t("bothDirections")}</div></div>`);
    parts.push(`<div class="bbf-card"><div class="k">${t("typicalError")}</div><div class="v">${mae === null ? "-" : "±" + fmtInt(mae)}<span class="u">${mae === null ? "" : t("vehUnit")}</span></div><div class="s">${mae === null ? (tier === "historical_3d" ? t("trafficHist3d") : t("trafficFcst1d")) : t("maeNote")}</div></div>`);
    return parts.join("");
  }

  function cardsWeather(h) {
    const hw = state.himawari.data;
    if (hw && hw.tbb_frames && hw.tbb_frames.length) {
      const fIdx = himawariIndex(h);
      const tbb = sampleHimawariPoint(fIdx, state.meta.kamera.lat, state.meta.kamera.lon);
      const s = (hw.summaries || [])[fIdx];
      const cIdx = tbb === null ? 1 : _classifyKelvin(tbb, hw.cloud_bins || [220, 260]);
      const rIdx = tbb === null ? 2 : _classifyKelvin(tbb, hw.risk_bins || [240, 265]);
      const cloudNames = [t("himawariCloudRain"), t("himawariCloudCloudy"), t("himawariCloudDry")];
      const riskNames = [t("himawariRiskDanger"), t("himawariRiskWatch"), t("himawariRiskSafe")];
      const leadMin = (hw.horizons_min || [])[fIdx] ?? fIdx * 10;
      const srcTier = (hw.frame_sources || [])[fIdx] || "himawari_ai";
      const isOm = srcTier === "open_meteo" || srcTier === "open_meteo_fallback";
      const isDirect = (hw.direct_horizons || []).includes(leadMin);
      const modeTxt = leadMin === 0 ? t("observed") : (isOm ? t("himawariOpenMeteo") : (isDirect ? t("himawariDirect") : t("himawariRollout")));
      const modelMap = {
        lightgbm: "LightGBM",
        xgboost: "XGBoost",
        catboost: "CatBoost",
        gradient_boosting: "GBDT",
        ann: "ANN",
      };
      const modelShort = isOm ? "Open-Meteo" : (modelMap[hw.model] || hw.model);
      const leadLbl = leadMin >= 120 ? `+${Math.round(leadMin / 60)} ${t("hoursUnit")}` : `+${leadMin} ${t("minutes")}`;
      const altSub = tbb === null ? "-" : (state.himawari.unit === "C" ? `${fmt1(tbb)} K` : `${fmt1(tbb - 273.15)} °C`);
      return [
        `<div class="bbf-card"><div class="k">${t("himawariTbb")}</div><div class="v">${fmtTempVal(tbb, 1)}<span class="u">${tempUnitLabel()}</span></div><div class="s">${altSub}</div></div>`,
        `<div class="bbf-card"><div class="k">${t("himawariCloudCard")}</div><div class="v">${cloudNames[cIdx]}</div><div class="s">${s ? t("himawariRainPct", { n: s.cloud_pct[0] }) : "-"}</div></div>`,
        `<div class="bbf-card"><div class="k">${t("himawariRiskCard")}</div><div class="v">${riskNames[rIdx]}</div><div class="s">${s ? t("himawariDangerPct", { n: s.risk_pct[0] }) : "-"}</div></div>`,
        `<div class="bbf-card"><div class="k">${t("himawariModelCard")}</div><div class="v">${modelShort}</div><div class="s">${leadLbl} · ${modeTxt}</div></div>`,
      ].join("");
    }
    const rain = seriAt("hujan", h);
    return [
      `<div class="bbf-card"><div class="k">${t("rain")}</div><div class="v">${fmt1(rain)}<span class="u">${t("rainUnit")}</span></div><div class="s">${rainClass(rain)}</div></div>`,
      `<div class="bbf-card"><div class="k">${t("temperature")}</div><div class="v">${fmt1(seriAt("suhu", h))}<span class="u">°C</span></div><div class="s">${t("humidity", { n: fmtInt(seriAt("rh", h)) })}</div></div>`,
      `<div class="bbf-card"><div class="k">${t("cloud")}</div><div class="v">${fmtInt(seriAt("awan", h))}<span class="u">%</span></div></div>`,
      `<div class="bbf-card"><div class="k">${t("wind")}</div><div class="v">${fmt1(seriAt("angin", h))}<span class="u">${t("speedUnit")}</span></div></div>`,
    ].join("");
  }

  function sliderText(h) {
    const mins = horizonMinutes(h);
    const d = timeAt(h);
    const lead = mins >= 120 ? `+${Math.floor(mins / 60)} ${t("hoursUnit")}${mins % 60 ? ` ${mins % 60} ${t("minutes")}` : ""}` : `+${mins} ${t("minutes")}`;
    const dayStr = mins >= 720 ? `${dayLabel(d.toISOString())} ` : "";
    return `${lead} · ${dayStr}${hhmm(d)} WIB`;
  }

  function updateView() {
    if (!state.data) return;
    [["#bbfTraffic", state.hTraffic], ["#bbfWeather", state.hWeather]].forEach(([id, h]) => {
      $(id).value = h;
      $(`${id}Val`).textContent = sliderText(h);
      $(id).setAttribute("aria-valuetext", sliderText(h));
    });
    $("#bbfTrafficHead").textContent = state.hTraffic === 0 ? t("headNow") : t("headTraffic", { time: sliderText(state.hTraffic) });
    $("#bbfWeatherHead").textContent = t("headWeather", { time: sliderText(state.hWeather) });
    $("#bbfTrafficCards").innerHTML = cardsTraffic(state.hTraffic);
    $("#bbfWeatherCards").innerHTML = cardsWeather(state.hWeather);
    Object.values(state.charts).forEach((c) => c && c.update("none"));
    renderHeatControls();
    renderRainTicks();
    renderLayers();
  }

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".bbf-seg button[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
    const hint = $("#bbfModeHint");
    hint.setAttribute("data-i18n", mode === "terkunci" ? "hintLocked" : "hintFree");
    hint.textContent = t(hint.getAttribute("data-i18n"));
    if (mode === "terkunci") state.hWeather = state.hTraffic;
    updateView();
  }

  function fail(key, err) {
    console.error(key, err);
    state.failKey = key;
    $("#bbfFail").textContent = t(key);
    $("#bbfFail").hidden = false;
  }

  async function getJson(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.reason || res.status);
    return data;
  }

  // "latih s.d. 22 Nov" dari server
  function splitLabel(text) {
    const match = /^latih s\.d\. (\d+) Nov$/.exec(text || "");
    if (!match) return text;
    const date = new Date(Date.UTC(2026, 10, Number(match[1])));
    return t("trainedUntil", { date: date.toLocaleDateString(I18n.locale, { day: "numeric", month: "short", timeZone: "UTC" }) });
  }

  function renderNote() {
    const { meta, data } = state;
    if (data && data.data_mode === "realtime_dummy") {
      const hwSrc = (state.himawari.data && state.himawari.data.dummy_source_time) || "-";
      const trSrc = data.dummy_source_asal ? `${dayLabel(data.dummy_source_asal)} ${hhmm(new Date(data.dummy_source_asal))} WIB` : "-";
      $("#bbfNote").textContent = t("realtimeDummyNote", {
        trafficSrc: trSrc,
        weatherSrc: hwSrc,
        point: `${meta.kamera.lat.toFixed(5)}, ${meta.kamera.lon.toFixed(5)}`,
      });
      return;
    }
    $("#bbfNote").textContent = t("note", {
      model: I18n.v(meta.model), split: splitLabel(data.model), source: I18n.v(meta.cuaca_sumber),
      remark: I18n.v(meta.catatan), point: `${meta.kamera.lat.toFixed(5)}, ${meta.kamera.lon.toFixed(5)}`,
    });
  }

  function renderRainTicks() {
    const hw = state.himawari.data;
    const bar = $("#bbfHimawariLegendBar");
    const colorWrap = $("#bbfHimawariColorWrap");
    if (hw && hw.tbb_frames && hw.tbb_frames.length) {
      if (colorWrap) colorWrap.style.display = state.himawari.mode === "tbb" ? "block" : "none";
      const autoBtn = $("#bbfHimawariAuto");
      if (autoBtn) autoBtn.setAttribute("aria-pressed", String(state.himawari.autoRange));
      const fIdx = himawariIndex(state.hWeather);
      const [lo, hi] = _himawariRange(fIdx);
      const minEl = $("#bbfHimawariMin"), maxEl = $("#bbfHimawariMax");
      if (minEl && document.activeElement !== minEl) minEl.value = lo;
      if (maxEl && document.activeElement !== maxEl) maxEl.value = hi;

      if (state.himawari.mode === "cloud") {
        if (bar) bar.style.background = "linear-gradient(90deg,#08285B 0%,#08285B 33%,#6A727D 33%,#6A727D 66%,#B89300 66%,#B89300 100%)";
        $("#bbfRainTicks").innerHTML = [t("himawariCloudRain"), t("himawariCloudCloudy"), t("himawariCloudDry")].map((s) => `<span>${s}</span>`).join("");
      } else if (state.himawari.mode === "risk") {
        if (bar) bar.style.background = "linear-gradient(90deg,#9B0000 0%,#9B0000 33%,#B89300 33%,#B89300 66%,#217C00 66%,#217C00 100%)";
        $("#bbfRainTicks").innerHTML = [t("himawariRiskDanger"), t("himawariRiskWatch"), t("himawariRiskSafe")].map((s) => `<span>${s}</span>`).join("");
      } else {
        if (bar) bar.style.background = HIMAWARI_GRADIENT;
        const mid = Math.round((lo + hi) / 2);
        const u = tempUnitLabel();
        $("#bbfRainTicks").innerHTML = [`${fmtTempVal(lo, 0)} ${u}`, `${fmtTempVal(mid, 0)} ${u}`, `${fmtTempVal(hi, 0)} ${u}`].map((s) => `<span>${s}</span>`).join("");
      }
      return;
    }
    if (bar) bar.style.background = "linear-gradient(90deg, rgba(37, 99, 235, 0.25), rgba(37, 99, 235, 0.85))";
    $("#bbfRainTicks").innerHTML = [(0.1).toLocaleString(I18n.locale), (2.5).toLocaleString(I18n.locale), `≥ ${RAIN_MAX} ${t("rainUnit")}`]
      .map((s) => `<span>${s}</span>`).join("");
  }

  function setRoadCredit() {
    const control = state.maps.road && state.maps.road.map.attributionControl;
    if (!control || !state.road) return;
    if (state.roadCredit) control.removeAttribution(state.roadCredit);
    state.roadCredit = t("roadCredit");
    control.addAttribution(state.roadCredit);
  }

  // teks yang dibuat skrip ini; teks statis sudah diganti oleh I18n
  function relocalize() {
    renderRainTicks();
    $("#bbfHeatError").textContent = "";
    if (!$("#bbfFail").hidden) $("#bbfFail").textContent = t(state.failKey);
    setRoadCredit();
    if (!state.meta) return;
    const origin = $("#bbfOrigin");
    const selected = origin.value;
    origin.innerHTML = originOptions();
    origin.value = selected;
    if (!state.data) return;
    renderNote();
    buildCharts();
    updateView();
  }

  async function loadOrigin(iso) {
    try {
      state.data = await getJson(`/api/buahbatu/forecast?asal=${encodeURIComponent(iso)}&horizon_hours=1&traffic_source=${encodeURIComponent(state.trafficSource)}`);
    } catch (err) {
      fail("failLoad", err);
      return;
    }
    $("#bbfFail").hidden = true;
    const maxIdx = maxHorizonIndex();
    $("#bbfTraffic").max = $("#bbfWeather").max = maxIdx;
    if (state.hTraffic > maxIdx) state.hTraffic = maxIdx;
    if (state.hWeather > maxIdx) state.hWeather = maxIdx;
    if (state.heat.auto) autoRange();
    $("#bbfOrigin").value = iso === "realtime" ? "realtime" : state.data.asal;
    renderNote();
    buildCharts();
    updateView();
  }

  function wire() {
    $("#bbfOrigin").addEventListener("change", (e) => loadOrigin(e.target.value));
    document.querySelectorAll("[data-step]").forEach((b) => b.addEventListener("click", () => {
      const sel = $("#bbfOrigin");
      const i = Math.max(0, Math.min(sel.options.length - 1, sel.selectedIndex + parseInt(b.dataset.step, 10)));
      if (i !== sel.selectedIndex) loadOrigin(sel.options[i].value);
    }));
    document.querySelectorAll(".bbf-seg button[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
    $("#bbfTraffic").addEventListener("input", (e) => {
      state.hTraffic = parseInt(e.target.value, 10) || 0;
      if (state.mode === "terkunci") state.hWeather = state.hTraffic;
      updateView();
    });
    $("#bbfWeather").addEventListener("input", (e) => {
      state.hWeather = parseInt(e.target.value, 10) || 0;
      if (state.mode === "terkunci") state.hTraffic = state.hWeather;
      updateView();
    });
    ["min", "max"].forEach((k) => {
      const input = $(`#bbfHeat_${k}`);
      input.addEventListener("input", setHeatRange);
      input.addEventListener("blur", () => { $("#bbfHeatError").textContent = ""; renderHeatControls(); });
    });
    $("#bbfHeatAuto").addEventListener("click", () => {
      state.heat.auto = true;
      autoRange();
      $("#bbfHeatError").textContent = "";
      renderHeatControls();
      renderLayers();
    });
    document.querySelectorAll("[data-focus]").forEach((b) => b.addEventListener("click", () => focusMap(b.dataset.focus)));

    document.querySelectorAll("[data-hmode]").forEach((b) => b.addEventListener("click", () => {
      state.himawari.mode = b.dataset.hmode;
      document.querySelectorAll("[data-hmode]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.hmode === state.himawari.mode)));
      renderRainTicks();
      renderRain();
    }));

    document.querySelectorAll("[data-hunit]").forEach((b) => b.addEventListener("click", () => {
      state.himawari.unit = b.dataset.hunit;
      try { localStorage.setItem("tenkou-temp-unit", state.himawari.unit); } catch (e) {}
      document.querySelectorAll("[data-hunit]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.hunit === state.himawari.unit)));
      if (state.data) {
        buildCharts();
        updateView();
      } else {
        renderRainTicks();
      }
    }));
    document.querySelectorAll("[data-hunit]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.hunit === state.himawari.unit)));

    const hModel = $("#bbfHimawariModel");
    if (hModel) hModel.addEventListener("change", (e) => {
      state.himawari.model = e.target.value;
      loadHimawari();
    });
    document.querySelectorAll("[data-tsrc]").forEach((b) => b.addEventListener("click", () => {
      state.trafficSource = b.dataset.tsrc;
      document.querySelectorAll("[data-tsrc]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.tsrc === state.trafficSource)));
      loadOrigin($("#bbfOrigin").value || "realtime");
    }));
    document.querySelectorAll("[data-hmhor]").forEach((b) => b.addEventListener("click", () => {
      if (b.disabled) return;
      state.himawari.modelHorizon = b.dataset.hmhor;
      document.querySelectorAll("[data-hmhor]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.hmhor === state.himawari.modelHorizon)));
      loadHimawari();
    }));
    document.querySelectorAll("[data-hsrc]").forEach((b) => b.addEventListener("click", () => {
      state.himawari.sourceMode = b.dataset.hsrc;
      document.querySelectorAll("[data-hsrc]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.hsrc === state.himawari.sourceMode)));
      loadHimawari();
    }));
    const hOrigin = $("#bbfHimawariOrigin");
    if (hOrigin) hOrigin.addEventListener("change", (e) => {
      state.himawari.origin = e.target.value;
      loadHimawari();
    });
    const hAuto = $("#bbfHimawariAuto");
    if (hAuto) hAuto.addEventListener("click", () => {
      state.himawari.autoRange = !state.himawari.autoRange;
      if (!state.himawari.autoRange) {
        const [lo, hi] = _himawariRange(himawariIndex(state.hWeather));
        state.himawari.minK = lo;
        state.himawari.maxK = hi;
      }
      renderRainTicks();
      renderRain();
    });
    const hMin = $("#bbfHimawariMin"), hMax = $("#bbfHimawariMax");
    if (hMin) hMin.addEventListener("input", (e) => {
      state.himawari.autoRange = false;
      const curMax = hMax ? parseInt(hMax.value, 10) : state.himawari.maxK;
      state.himawari.minK = Math.min(parseInt(e.target.value, 10) || 180, curMax - 2);
      state.himawari.maxK = Math.max(curMax, state.himawari.minK + 2);
      renderRainTicks();
      renderRain();
    });
    if (hMax) hMax.addEventListener("input", (e) => {
      state.himawari.autoRange = false;
      const curMin = hMin ? parseInt(hMin.value, 10) : state.himawari.minK;
      state.himawari.maxK = Math.max(parseInt(e.target.value, 10) || 315, curMin + 2);
      state.himawari.minK = Math.min(curMin, state.himawari.maxK - 2);
      renderRainTicks();
      renderRain();
    });
    const hOp = $("#bbfHimawariOpacity");
    if (hOp) hOp.addEventListener("input", (e) => {
      state.himawari.opacity = (parseInt(e.target.value, 10) || 72) / 100;
      renderRain();
    });
  }

  async function loadHimawari() {
    try {
      const qs = new URLSearchParams({
        model: state.himawari.model,
        horizon_hours: "1",
        model_horizon: state.himawari.modelHorizon,
        source_mode: state.himawari.sourceMode,
      });
      if (state.himawari.origin) qs.set("origin", state.himawari.origin);
      const data = await getJson(`/api/weather/himawari/forecast?${qs.toString()}`);
      state.himawari.data = data;
      const avail = data.available_model_horizons || ["10"];
      document.querySelectorAll("[data-hmhor]").forEach((x) => {
        const mh = x.dataset.hmhor;
        const ok = mh === "auto" || avail.includes(mh);
        x.disabled = !ok || state.himawari.sourceMode === "open_meteo";
        x.style.opacity = x.disabled ? "0.45" : "1";
        x.setAttribute("aria-pressed", String(mh === (data.model_horizon || state.himawari.modelHorizon)));
      });
      if (data.selected_origin) state.himawari.origin = data.selected_origin;
      if (!state.himawari.boundary) {
        try { state.himawari.boundary = await getJson("/api/weather/himawari/boundary"); } catch (e) { /* opsional */ }
      }
      const sel = $("#bbfHimawariOrigin");
      if (sel && (data.available_origins || []).length) {
        sel.innerHTML = data.available_origins.map((o) => `<option value="${o.key}" ${o.key === state.himawari.origin ? "selected" : ""}>${o.label}</option>`).join("");
      }
      focusMap("rain");
      if (state.data) {
        buildCharts();
        updateView();
      }
    } catch (err) {
      console.warn("Himawari forecast unavailable on /ramalan/buahbatu:", err);
    }
  }

  function wireTheme() {
    $("#bbfTheme").addEventListener("click", () => {
      const next = theme() === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("cctv-theme", next); } catch (e) { /* penyimpanan diblokir */ }
      Object.values(state.maps).forEach((m) => {
        if (!m) return;
        m.map.removeLayer(m.tiles);
        m.tiles = makeTiles(m.map);
      });
      if (state.data) { buildCharts(); updateView(); }
    });
  }

  async function start() {
    wireTheme();
    renderRainTicks();
    I18n.onChange(relocalize);
    try {
      state.meta = await getJson("/api/buahbatu/forecast/meta");
    } catch (err) {
      fail("failMeta", err);
      return;
    }
    $("#bbfOrigin").innerHTML = originOptions();
    $("#bbfTraffic").max = $("#bbfWeather").max = Math.min(12, state.meta.h_max);
    $("#bbfLegendBar").style.background = HEAT_GRADIENT;
    state.maps = { road: makeMap("bbfRoadMap"), rain: makeMap("bbfRainMap") };
    try {
      state.road = await getJson(ROAD_URL);
      setRoadCredit();
    } catch (err) {
      fail("failRoad", err);
    }
    wire();
    focusMap("road");
    focusMap("rain");
    await Promise.all([
      loadOrigin("realtime"),
      loadHimawari(),
    ]);
  }

  // untuk pengujian
  window.BuahBatuForecast = { state };
  start();
})();
