"""Zero-dependency-frontend interactive web simulator running locally and on Hugging Face Spaces."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any

from aiohttp import web

from nano_voice_agent.config import DEMO_CATALOG_PATH
from nano_voice_agent.demo.cli import DemoSession, SHOWCASE_PRESETS

_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>nano-voice-agent — Interactive Smart-Home Floorplan Simulator</title>
<style>
  :root {
    --bg: #060a11;
    --surface: #0b111d;
    --panel: #101827;
    --card: #152033;
    --card-hover: #1b2942;
    --border: #22324c;
    --border-bright: #334a70;
    --text: #eef3fc;
    --muted: #8fa3c2;
    --dim: #5d7090;
    --accent: #58a6ff;
    --cyan: #39d0d8;
    --green: #3fb950;
    --amber: #f0b44c;
    --purple: #bc8cff;
    --red: #f85149;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background:
      radial-gradient(1100px 520px at 18% -8%, rgba(88, 166, 255, 0.11), transparent 62%),
      radial-gradient(900px 480px at 85% -4%, rgba(188, 140, 255, 0.08), transparent 58%),
      var(--bg);
    color: var(--text);
    line-height: 1.4;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }

  /* Slim single-row header */
  header {
    padding: 8px 20px;
    border-bottom: 1px solid var(--border);
    background: rgba(11, 17, 29, 0.88);
    backdrop-filter: blur(10px);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    position: sticky;
    top: 0;
    z-index: 30;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-mark {
    width: 26px; height: 26px; border-radius: 7px;
    background: linear-gradient(135deg, #58a6ff, #bc8cff);
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.84rem; color: #060a11;
    box-shadow: 0 0 14px rgba(88, 166, 255, 0.35);
  }
  .brand h1 { margin: 0; font-size: 1.04rem; font-weight: 700; letter-spacing: -0.02em; }
  .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    font-size: 0.74rem; padding: 4px 10px; border-radius: 999px;
    background: var(--card); border: 1px solid var(--border); color: var(--muted);
    font-weight: 500; white-space: nowrap; font-variant-numeric: tabular-nums;
  }
  .pill.ok { border-color: rgba(63, 185, 80, 0.5); color: var(--green); background: rgba(63, 185, 80, 0.09); }
  .pill.warn { border-color: rgba(240, 180, 76, 0.5); color: var(--amber); background: rgba(240, 180, 76, 0.09); }
  .pill.lat { border-color: rgba(88, 166, 255, 0.45); color: var(--accent); background: rgba(88, 166, 255, 0.09); font-weight: 700; }
  .mode-switch {
    display: inline-flex; background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 2px; gap: 2px;
  }
  .mode-btn {
    background: transparent; color: var(--muted); border: 0; border-radius: 6px;
    padding: 4px 11px; font-size: 0.77rem; font-weight: 600; cursor: pointer;
    transition: background 0.15s, color 0.15s;
  }
  .mode-btn:hover { color: var(--text); }
  .mode-btn.active { background: var(--accent); color: #06101c; }
  button.sec {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 11px; font-size: 0.77rem; font-weight: 500; cursor: pointer;
    transition: border-color 0.15s, color 0.15s;
  }
  button.sec:hover { border-color: var(--accent); color: var(--accent); }

  /* Main shell: full-width hero floorplan on top + compact dock below */
  main {
    flex: 1;
    width: 100%;
    max-width: 1380px;
    margin: 0 auto;
    padding: 10px 18px 10px 18px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  /* Hero floorplan stage */
  .stage {
    position: relative;
    background: linear-gradient(180deg, #0b1220 0%, #090f1b 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 10px 12px 8px 12px;
    box-shadow: 0 18px 46px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    overflow: hidden;
  }
  .stage-bar {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0 6px 6px 6px; gap: 10px; flex-wrap: wrap;
  }
  .stage-hint {
    font-size: 0.74rem; color: var(--dim);
    display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
  }
  .legend-dot {
    display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; vertical-align: -1px;
  }
  #floorplanSvg {
    width: 100%;
    height: auto;
    display: block;
    user-select: none;
    max-height: 59vh;
  }

  /* SVG animations & interactive states */
  .fp-device { cursor: pointer; transition: opacity 0.2s ease; }
  .fp-device:hover .fp-hover-ring { opacity: 0.85; }
  .fp-hover-ring { opacity: 0; transition: opacity 0.15s ease; pointer-events: none; }
  .fp-glow { transition: opacity 0.35s ease, r 0.35s ease; pointer-events: none; }
  .fp-room-tint { transition: opacity 0.4s ease; pointer-events: none; }
  .fp-vacuum-mover { transition: transform 0.75s cubic-bezier(0.22, 1, 0.36, 1); }

  @keyframes pulseChanged {
    0%   { opacity: 0.95; transform: scale(0.92); }
    50%  { opacity: 0.45; transform: scale(1.16); }
    100% { opacity: 0.95; transform: scale(0.92); }
  }
  @keyframes pulseInspected {
    0%   { opacity: 0.9; stroke-dashoffset: 0; }
    100% { opacity: 0.35; stroke-dashoffset: 18; }
  }
  @keyframes mistRise {
    0%   { opacity: 0; transform: translateY(4px); }
    45%  { opacity: 0.85; }
    100% { opacity: 0; transform: translateY(-9px); }
  }
  @keyframes soundWave {
    0%   { opacity: 0.9; transform: scale(0.86); }
    100% { opacity: 0; transform: scale(1.38); }
  }
  @keyframes vacSpin {
    0%   { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
  }
  @keyframes calloutPop {
    0%   { opacity: 0; transform: translateY(4px); }
    100% { opacity: 1; transform: translateY(0); }
  }
  .anim-changed { transform-box: fill-box; transform-origin: center; animation: pulseChanged 1.8s ease-in-out infinite; }
  .anim-inspected { animation: pulseInspected 1.2s linear infinite; }
  .anim-mist-1 { animation: mistRise 2.1s ease-out infinite; }
  .anim-mist-2 { animation: mistRise 2.1s ease-out 0.7s infinite; }
  .anim-mist-3 { animation: mistRise 2.1s ease-out 1.4s infinite; }
  .anim-wave-1 { transform-box: fill-box; transform-origin: center; animation: soundWave 1.6s ease-out infinite; }
  .anim-wave-2 { transform-box: fill-box; transform-origin: center; animation: soundWave 1.6s ease-out 0.8s infinite; }
  .anim-vac-spin { transform-box: fill-box; transform-origin: center; animation: vacSpin 3.2s linear infinite; }
  .callout-group { animation: calloutPop 0.22s ease-out; pointer-events: none; }

  /* Floating tooltip on hover */
  .tooltip {
    position: fixed;
    z-index: 60;
    pointer-events: none;
    background: rgba(11, 18, 32, 0.96);
    border: 1px solid var(--border-bright);
    border-radius: 9px;
    padding: 8px 11px;
    font-size: 0.77rem;
    color: var(--text);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.55);
    max-width: 260px;
    display: none;
  }
  .tooltip-title { font-weight: 700; color: var(--text); margin-bottom: 3px; }
  .tooltip-meta { color: var(--muted); font-size: 0.73rem; line-height: 1.45; }
  .tooltip-cta { color: var(--accent); font-size: 0.7rem; margin-top: 4px; opacity: 0.9; }

  /* Compact bottom command & horizontal trace dock */
  .dock {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 10px 15px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
  }
  .cmd-row { display: flex; gap: 8px; align-items: center; }
  .cmd-input-wrap {
    flex: 1; display: flex; align-items: center;
    background: var(--card); border: 1px solid var(--border-bright);
    border-radius: 10px; padding: 0 12px; gap: 8px;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  .cmd-input-wrap:focus-within {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.15);
  }
  .cmd-mic-icon { color: var(--accent); font-size: 0.95rem; opacity: 0.85; flex-shrink: 0; }
  input[type=text] {
    flex: 1; background: transparent; border: 0; color: var(--text);
    padding: 10px 2px; font-size: 0.95rem; outline: none;
  }
  input[type=text]::placeholder { color: var(--dim); }
  button.primary {
    background: linear-gradient(135deg, #58a6ff, #428fe8);
    color: #06101c; font-weight: 700; border: 0;
    border-radius: 10px; padding: 10px 20px; cursor: pointer; font-size: 0.88rem;
    transition: opacity 0.15s, transform 0.1s;
    white-space: nowrap;
  }
  button.primary:hover { opacity: 0.94; }
  button.primary:active { transform: scale(0.98); }
  button.primary:disabled { opacity: 0.5; cursor: wait; }

  /* Compact row of preset chips (wraps cleanly on narrow screens, no white scrollbar) */
  .presets-row {
    display: flex; align-items: center; gap: 6px;
    flex-wrap: wrap;
  }
  .presets-label {
    font-size: 0.72rem; color: var(--dim); text-transform: uppercase;
    letter-spacing: 0.06em; font-weight: 600; flex-shrink: 0; margin-right: 2px;
  }
  .preset-chip {
    background: var(--card); border: 1px solid var(--border); color: var(--text);
    border-radius: 999px; padding: 4px 11px; font-size: 0.76rem; font-weight: 500;
    cursor: pointer; white-space: nowrap; flex-shrink: 0;
    transition: border-color 0.15s, background 0.15s, color 0.15s;
  }
  .preset-chip:hover { border-color: var(--accent); background: var(--card-hover); color: #ffffff; }
  .preset-chip.active-chip { border-color: var(--accent); background: rgba(88, 166, 255, 0.16); color: #bfe0ff; }

  /* Horizontal trace & reply strip */
  .trace-strip {
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; flex-wrap: wrap;
    padding-top: 8px; border-top: 1px solid rgba(255, 255, 255, 0.06);
    min-height: 36px;
  }
  .trace-chain {
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap; flex: 1;
  }
  .trace-arrow { color: var(--dim); font-size: 0.78rem; font-weight: 700; }
  .trace-pill {
    display: inline-flex; align-items: center; gap: 5px;
    background: var(--card); border: 1px solid var(--border);
    border-left-width: 3px; border-radius: 7px;
    padding: 4px 9px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.76rem; color: var(--text);
  }
  .trace-pill.trigger, .trace-pill.select_entities { border-left-color: var(--cyan); }
  .trace-pill.get_state { border-left-color: var(--amber); }
  .trace-pill.set_state, .trace-pill.action { border-left-color: var(--green); }
  .trace-pill.speak_state, .trace-pill.answer { border-left-color: var(--purple); }
  .trace-pill.stop { border-left-color: var(--dim); color: var(--muted); }
  .trace-pill.accidental_drop { border-left-color: var(--red); }
  .trace-tag { font-weight: 700; }
  .trace-pill.trigger .trace-tag, .trace-pill.select_entities .trace-tag { color: var(--cyan); }
  .trace-pill.get_state .trace-tag { color: var(--amber); }
  .trace-pill.set_state .trace-tag, .trace-pill.action .trace-tag { color: var(--green); }
  .trace-pill.speak_state .trace-tag, .trace-pill.answer .trace-tag { color: var(--purple); }
  .trace-pill.accidental_drop .trace-tag { color: var(--red); }
  .trace-dim { color: var(--muted); }
  .trace-idle { color: var(--muted); font-size: 0.82rem; }

  .reply-pill {
    display: inline-flex; align-items: center; gap: 7px;
    background: rgba(188, 140, 255, 0.12); border: 1px solid rgba(188, 140, 255, 0.42);
    border-radius: 9px; padding: 5px 12px; font-size: 0.82rem; color: var(--text);
    max-width: 100%;
  }
  .reply-pill strong { color: var(--purple); font-weight: 700; white-space: nowrap; }
  .silent-pill {
    font-size: 0.76rem; color: var(--green);
    background: rgba(63, 185, 80, 0.09); border: 1px solid rgba(63, 185, 80, 0.3);
    border-radius: 999px; padding: 4px 10px; white-space: nowrap;
  }

  /* Overflow bar for custom non-demo catalogs */
  .overflow-bar {
    display: none; flex-wrap: wrap; gap: 6px; padding: 8px 12px;
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    font-size: 0.76rem; color: var(--muted);
  }

  footer {
    padding: 8px 20px; border-top: 1px solid var(--border); color: var(--dim);
    font-size: 0.74rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px;
  }
  footer a { color: var(--muted); text-decoration: none; }
  footer a:hover { color: var(--accent); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-mark">N</span>
    <h1>nano-voice-agent</h1>
    <span class="pill" id="modeBadge">Loading...</span>
  </div>
  <div class="header-right">
    <div class="mode-switch" role="group" aria-label="Harness Mode">
      <button class="mode-btn active" id="btnModeAgentic" onclick="switchMode('agentic')">Agentic Loop</button>
      <button class="mode-btn" id="btnModeCascade" onclick="switchMode('cascade')">3-Stage Cascade</button>
    </div>
    <span class="pill lat" id="hdrLatency" title="Last end-to-end local inference latency">— ms</span>
    <span class="pill" id="hdrArch">17M–32M Encoders · Local</span>
    <button class="sec" onclick="resetHome()">Reset Home</button>
  </div>
</header>

<main>
  <section class="stage">
    <div class="stage-bar">
      <div class="stage-hint">
        <span><span class="legend-dot" style="background:#f5c16c;box-shadow:0 0 6px #f5c16c;"></span>Active light / fixture</span>
        <span><span class="legend-dot" style="background:#f0b44c;"></span>Inspected (<code>get_state</code>)</span>
        <span><span class="legend-dot" style="background:#3fb950;box-shadow:0 0 6px #3fb950;"></span>Changed by command</span>
        <span style="color:#7890b3;">Click any fixture to toggle · Hover for details</span>
      </div>
      <span class="pill" id="changedBadge">Ready</span>
    </div>

    <svg id="floorplanSvg" viewBox="0 0 1160 510" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Interactive 8-room smart-home floorplan">
      <defs>
        <pattern id="bpGrid" width="24" height="24" patternUnits="userSpaceOnUse">
          <path d="M 24 0 L 0 0 0 24" fill="none" stroke="rgba(88,166,255,0.045)" stroke-width="1" />
        </pattern>
        <pattern id="deckPlanks" width="20" height="10" patternUnits="userSpaceOnUse">
          <line x1="0" y1="10" x2="20" y2="10" stroke="rgba(227,179,110,0.09)" stroke-width="1" />
        </pattern>
        <pattern id="bathTile" width="16" height="16" patternUnits="userSpaceOnUse">
          <path d="M 16 0 L 0 0 0 16" fill="none" stroke="rgba(120,190,255,0.06)" stroke-width="1" />
        </pattern>
        <filter id="softGlow" x="-80%" y="-80%" width="260%" height="260%">
          <feGaussianBlur stdDeviation="20" />
        </filter>
        <g id="fpLightDefs"></g>
        <linearGradient id="skyDay" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#13223a" />
          <stop offset="100%" stop-color="#0d1729" />
        </linearGradient>
        <linearGradient id="skyNight" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#090e1c" />
          <stop offset="100%" stop-color="#070a14" />
        </linearGradient>
      </defs>

      <!-- Architectural blueprint backdrop -->
      <rect x="0" y="0" width="1160" height="510" fill="url(#bpGrid)" rx="10" />
      <g id="fpStaticShell"></g>
      <g id="fpLightPools"></g>
      <g id="fpFurniture"></g>
      <g id="fpWallsAndLabels"></g>
      <g id="fpDevices"></g>
      <g id="fpAmbientHud"></g>
      <g id="fpCallouts"></g>
    </svg>
  </section>

  <div class="overflow-bar" id="overflowBar"></div>

  <section class="dock">
    <div class="cmd-row">
      <div class="cmd-input-wrap">
        <span class="cmd-mic-icon" aria-hidden="true">⌘</span>
        <input id="cmdInput" type="text" placeholder="Try a voice command — e.g. 'if the living room TV is on, pause it' or 'clean the kitchen'" onkeydown="if(event.key==='Enter') runCmd()" />
      </div>
      <button class="primary" id="runBtn" onclick="runCmd()">Run</button>
    </div>

    <div class="presets-row" id="presets"></div>

    <div class="trace-strip">
      <div class="trace-chain" id="traceBox">
        <span class="trace-idle">Pick a preset chip above, click a device on the floorplan, or type any smart-home command.</span>
      </div>
      <div id="replyArea"></div>
    </div>
  </section>
</main>

<div class="tooltip" id="tooltip"></div>

<footer>
  <span>Apache-2.0 · 8-Room / 55-Entity Local OpenVINO Smart-Home Simulator</span>
  <span style="display:flex;gap:14px;">
    <a href="https://github.com/romand001/nano-voice-agent" target="_blank" rel="noreferrer">GitHub</a>
    <a href="https://huggingface.co/romand001/nano-voice-agent-models" target="_blank" rel="noreferrer">Hugging Face Models</a>
    <a href="https://romand001.github.io/nano-voice-agent/" target="_blank" rel="noreferrer">Technical Site &amp; Paper</a>
  </span>
</footer>

<script>
const PRESETS = __PRESETS_JSON__;
const SHORT_PRESET_LABELS = {
  'Direct': 'Warm Lamp',
  'Relative': 'Brighten Kitchen',
  'Conditional': 'Pause TV if On',
  'Compound': 'Patio + Humidifier',
  'Status': 'Patio Camera?',
  'Media Query': 'Play Spotify',
  'Timer': '5m Pasta Timer',
  'Weather': 'Weather?',
  'Accidental': 'Accidental Wake',
};

// Connected 8-room architectural floorplan geometry (viewBox 1160 x 510).
const ROOMS_GEO = {
  patio:       { x: 24,  y: 18,  w: 510, h: 124, name: 'PATIO',       outdoor: true,  cx: 279, cy: 84  },
  living_room: { x: 24,  y: 150, w: 390, h: 344, name: 'LIVING ROOM', outdoor: false, cx: 219, cy: 324 },
  kitchen:     { x: 414, y: 150, w: 340, h: 198, name: 'KITCHEN',     outdoor: false, cx: 560, cy: 256 },
  dining_room: { x: 414, y: 348, w: 206, h: 146, name: 'DINING ROOM', outdoor: false, cx: 517, cy: 422 },
  hallway:     { x: 620, y: 348, w: 134, h: 146, name: 'HALLWAY',     outdoor: false, cx: 687, cy: 422 },
  office:      { x: 754, y: 150, w: 202, h: 174, name: 'OFFICE',      outdoor: false, cx: 855, cy: 240 },
  bathroom:    { x: 956, y: 150, w: 180, h: 174, name: 'BATHROOM',    outdoor: false, cx: 1046, cy: 238 },
  bedroom:     { x: 754, y: 324, w: 382, h: 170, name: 'BEDROOM',     outdoor: false, cx: 945, cy: 408 },
};

// Anchor positions & distinctive visual fixture types for every demo-catalog entity.
const DEVICE_LAYOUT = {
  // Patio
  'light.patio_string_lights':       { x: 248, y: 54,  kind: 'string_lights', room: 'patio',       short: 'String Lights' },
  'switch.patio_camera':             { x: 486, y: 108, kind: 'camera',        room: 'patio',       short: 'Patio Camera' },
  // Living Room
  'light.living_room_tv_backlight':  { x: 214, y: 173, kind: 'led_strip',     room: 'living_room', short: 'TV Backlight' },
  'media_player.living_room_tv':     { x: 214, y: 194, kind: 'tv',            room: 'living_room', short: 'Living Room TV' },
  'light.living_room_floor_lamp':    { x: 78,  y: 230, kind: 'floor_lamp',    room: 'living_room', short: 'Floor Lamp' },
  'media_player.living_room_speaker':{ x: 350, y: 232, kind: 'speaker',       room: 'living_room', short: 'LR Speaker' },
  'humidifier.living_room_humidifier':{ x: 84, y: 426, kind: 'humidifier',    room: 'living_room', short: 'Humidifier' },
  'vacuum.robot_vacuum':             { x: 352, y: 440, kind: 'vacuum',        room: 'living_room', short: 'Robot Vacuum' },
  // Kitchen
  'light.kitchen_spotlight_1':       { x: 472, y: 204, kind: 'spotlight',     room: 'kitchen',     short: 'Spotlight 1' },
  'light.kitchen_spotlight_2':       { x: 604, y: 204, kind: 'spotlight',     room: 'kitchen',     short: 'Spotlight 2' },
  'light.kitchen_spotlight_3':       { x: 472, y: 304, kind: 'spotlight',     room: 'kitchen',     short: 'Spotlight 3' },
  'light.kitchen_spotlight_4':       { x: 604, y: 304, kind: 'spotlight',     room: 'kitchen',     short: 'Spotlight 4' },
  'switch.coffee_maker':             { x: 702, y: 210, kind: 'coffee',        room: 'kitchen',     short: 'Coffee Maker' },
  'media_player.kitchen_speaker':    { x: 702, y: 298, kind: 'speaker',       room: 'kitchen',     short: 'Kitchen Speaker' },
  // Dining Room
  'light.dining_room_chandelier':    { x: 520, y: 422, kind: 'chandelier',    room: 'dining_room', short: 'Chandelier' },
  'light.dining_room_lamp':          { x: 446, y: 462, kind: 'table_lamp',    room: 'dining_room', short: 'Dining Lamp' },
  // Hallway
  'light.hallway_ceiling_1':         { x: 687, y: 394, kind: 'ceiling_light', room: 'hallway',     short: 'Hallway 1' },
  'light.hallway_ceiling_2':         { x: 687, y: 454, kind: 'ceiling_light', room: 'hallway',     short: 'Hallway 2' },
  // Office
  'light.office_desk_lamp':          { x: 834, y: 222, kind: 'desk_lamp',     room: 'office',      short: 'Desk Lamp' },
  'light.office_bookshelf_light':    { x: 924, y: 266, kind: 'shelf_strip',   room: 'office',      short: 'Bookshelf Light' },
  // Bathroom
  'light.bathroom_shower_light':     { x: 1092, y: 198, kind: 'shower_light', room: 'bathroom',    short: 'Shower Light' },
  'light.bathroom_vanity_1':         { x: 990, y: 282, kind: 'vanity_bulb',   room: 'bathroom',    short: 'Vanity 1' },
  'light.bathroom_vanity_2':         { x: 1034, y: 282, kind: 'vanity_bulb',  room: 'bathroom',    short: 'Vanity 2' },
  // Bedroom
  'light.bedroom_ceiling':           { x: 842, y: 408, kind: 'ceiling_light', room: 'bedroom',     short: 'Bedroom Ceiling' },
  'light.bedroom_left_nightstand':   { x: 922, y: 456, kind: 'nightstand',    room: 'bedroom',     short: 'Left Nightstand' },
  'light.bedroom_right_nightstand':  { x: 1096, y: 456, kind: 'nightstand',   room: 'bedroom',     short: 'Right Nightstand' },
};

let deviceMap = {};
let activeTimers = [];
let timerSyncedAt = Date.now();
let lastChanged = new Set();
let lastInspected = new Set();
let lastSpoken = new Set();
let activePresetIdx = -1;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

// Convert color temperature in Kelvin (2000K-6500K) to a warm/cool RGB triplet for light pools.
function kelvinToRgb(k) {
  const temp = Math.max(1800, Math.min(7000, Number(k || 3200))) / 100;
  let r, g, b;
  if (temp <= 66) {
    r = 255;
    g = Math.max(0, Math.min(255, 99.47 * Math.log(temp) - 161.12));
    b = temp <= 19 ? 0 : Math.max(0, Math.min(255, 138.52 * Math.log(temp - 10) - 305.04));
  } else {
    r = Math.max(0, Math.min(255, 329.7 * Math.pow(temp - 60, -0.1332)));
    g = Math.max(0, Math.min(255, 288.12 * Math.pow(temp - 60, -0.0755)));
    b = 255;
  }
  return [Math.round(r), Math.round(g), Math.round(b)];
}

function lightRgb(dev) {
  if (dev.rgb_color && dev.rgb_color.length === 3) return dev.rgb_color;
  if (dev.color_temp_kelvin) return kelvinToRgb(dev.color_temp_kelvin);
  return [255, 212, 132];
}

function appBrandColor(appName) {
  const a = String(appName || '').toLowerCase();
  if (a.includes('netflix')) return '#e50914';
  if (a.includes('spotify')) return '#1db954';
  if (a.includes('youtube')) return '#ff3838';
  if (a.includes('hdmi')) return '#58a6ff';
  return '#58a6ff';
}

function formatClock(totalSec) {
  const s = Math.max(0, Math.floor(totalSec));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const secs = s % 60;
  const pad = n => String(n).padStart(2, '0');
  return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
}

// Render static architectural shell, furniture silhouettes, and walls once.
function renderStaticBlueprint() {
  const shell = document.getElementById('fpStaticShell');
  const furn = document.getElementById('fpFurniture');
  const walls = document.getElementById('fpWallsAndLabels');

  // Room floor fills (Patio wood deck, Bathroom tile, Indoor slate floors).
  shell.innerHTML = `
    <rect id="skyBackdrop" x="550" y="18" width="586" height="124" rx="12" fill="url(#skyDay)" stroke="#233450" stroke-width="1.2" />
    <rect x="24" y="18" width="510" height="124" rx="10" fill="#131922" />
    <rect x="24" y="18" width="510" height="124" rx="10" fill="url(#deckPlanks)" stroke="#33435a" stroke-width="1.5" stroke-dasharray="6 4" />
    <rect x="24" y="150" width="1112" height="344" rx="8" fill="#0d1523" />
    <rect x="956" y="150" width="180" height="174" fill="url(#bathTile)" />
  `;

  // Subtle furniture silhouettes so every room is unmistakable at a glance.
  furn.innerHTML = `
    <g fill="rgba(130,165,215,0.06)" stroke="rgba(148,180,224,0.18)" stroke-width="1.2">
      <!-- Patio lounge & plants -->
      <rect x="64" y="88" width="96" height="32" rx="6" />
      <circle cx="48" cy="44" r="10" fill="rgba(63,185,80,0.09)" stroke="rgba(63,185,80,0.28)" />
      <circle cx="430" cy="44" r="10" fill="rgba(63,185,80,0.09)" stroke="rgba(63,185,80,0.28)" />

      <!-- Living Room: rug, TV console, L-sofa, coffee table -->
      <rect x="108" y="250" width="214" height="186" rx="10" fill="rgba(88,166,255,0.03)" stroke-dasharray="4 4" />
      <rect x="148" y="164" width="132" height="22" rx="4" />
      <rect x="148" y="274" width="132" height="44" rx="8" />
      <path d="M 124 342 H 302 V 412 H 264 V 378 H 124 Z" rx="6" />

      <!-- Kitchen: top & right counter, central island -->
      <path d="M 422 158 H 746 V 338 H 676 V 192 H 422 Z" />
      <rect x="492" y="232" width="122" height="46" rx="6" />

      <!-- Dining Room: table + 4 chairs -->
      <rect x="476" y="396" width="88" height="52" rx="7" />
      <rect x="492" y="384" width="20" height="8" rx="3" />
      <rect x="528" y="384" width="20" height="8" rx="3" />
      <rect x="492" y="452" width="20" height="8" rx="3" />
      <rect x="528" y="452" width="20" height="8" rx="3" />

      <!-- Hallway runner & front door swing -->
      <rect x="668" y="364" width="38" height="114" rx="4" fill="rgba(88,166,255,0.03)" stroke-dasharray="3 3" />
      <path d="M 664 494 A 34 34 0 0 1 698 460" fill="none" stroke="rgba(148,180,224,0.24)" stroke-dasharray="3 2" />

      <!-- Office: desk, chair, bookshelf -->
      <rect x="786" y="182" width="112" height="44" rx="5" />
      <circle cx="842" cy="248" r="15" />
      <rect x="928" y="220" width="18" height="90" rx="3" />

      <!-- Bathroom: shower glass enclosure, vanity & sink -->
      <rect x="1058" y="158" width="70" height="84" rx="5" fill="rgba(57,208,216,0.05)" stroke="rgba(57,208,216,0.28)" />
      <rect x="968" y="264" width="90" height="44" rx="5" />
      <ellipse cx="1012" cy="286" rx="16" ry="11" />

      <!-- Bedroom: rug, queen bed + pillows, nightstands -->
      <rect x="902" y="356" width="214" height="126" rx="8" fill="rgba(188,140,255,0.03)" stroke-dasharray="4 4" />
      <rect x="954" y="382" width="110" height="102" rx="7" />
      <rect x="964" y="452" width="40" height="22" rx="5" />
      <rect x="1014" y="452" width="40" height="22" rx="5" />
      <rect x="904" y="438" width="36" height="36" rx="5" />
      <rect x="1078" y="438" width="36" height="36" rx="5" />
    </g>
  `;

  // Architectural outer & interior walls with clean doorway openings + room names.
  walls.innerHTML = `
    <g stroke="#364e74" stroke-width="3" fill="none" stroke-linecap="round">
      <!-- Outer indoor perimeter (with Patio sliding door & front entry gap) -->
      <path d="M 24 150 H 165 M 255 150 H 1136 V 494 H 706 M 664 494 H 24 V 150" />
      <!-- Patio sliding door indicator -->
      <line x1="168" y1="150" x2="252" y2="150" stroke="#58a6ff" stroke-width="2" stroke-dasharray="5 4" opacity="0.65" />

      <!-- Living / Kitchen & Dining divider (doorway gap 282..330) -->
      <path d="M 414 150 V 274 M 414 330 V 494" />
      <!-- Kitchen / Dining & Hallway divider (pass-through gap 480..540 & 658..716) -->
      <path d="M 414 348 H 476 M 544 348 H 656 M 718 348 H 754" />
      <!-- Dining / Hallway divider (gap 388..444) -->
      <path d="M 620 348 V 386 M 620 446 V 494" />
      <!-- Center / Right wing divider (Office door 258..304, Bedroom door 370..422) -->
      <path d="M 754 150 V 256 M 754 306 V 368 M 754 424 V 494" />
      <!-- Office / Bathroom divider -->
      <path d="M 956 150 V 248 M 956 292 V 324" />
      <!-- Office+Bathroom / Bedroom divider (Bathroom door 1002..1046) -->
      <path d="M 754 324 H 998 M 1050 324 H 1136" />
    </g>

    <!-- Room labels -->
    <g font-size="11" font-weight="700" letter-spacing="1.4" fill="#92acd2"
       style="paint-order:stroke;stroke:#080e1a;stroke-width:4.5px;stroke-linejoin:round;">
      <text x="38" y="37">PATIO</text>
      <text x="38" y="171">LIVING ROOM</text>
      <text x="428" y="171">KITCHEN</text>
      <text x="428" y="369">DINING ROOM</text>
      <text x="632" y="369">HALLWAY</text>
      <text x="768" y="171">OFFICE</text>
      <text x="970" y="171">BATHROOM</text>
      <text x="768" y="346">BEDROOM</text>
    </g>
  `;
}

// Compute where the Robot Vacuum should sit (Living Room dock, or active cleaning room!).
function vacuumCoords(dev) {
  if (dev && dev.state === 'cleaning') {
    const areas = dev.cleaning_areas || [];
    if (areas.length && ROOMS_GEO[areas[0]]) {
      const r = ROOMS_GEO[areas[0]];
      return { x: r.cx, y: r.cy, moving: true };
    }
    return { x: 214, y: 318, moving: true };
  }
  return { x: DEVICE_LAYOUT['vacuum.robot_vacuum'].x, y: DEVICE_LAYOUT['vacuum.robot_vacuum'].y, moving: false };
}

// Render soft radial light-glow pools underneath fixtures so lit rooms glow realistically without hard rims.
function renderLightPools() {
  const layer = document.getElementById('fpLightPools');
  const defs = document.getElementById('fpLightDefs');
  const pools = [];
  const grads = [];
  let gIdx = 0;

  for (const [eid, pos] of Object.entries(DEVICE_LAYOUT)) {
    const dev = deviceMap[eid];
    if (!dev || dev.domain !== 'light' || dev.state !== 'on') continue;
    const [r, g, b] = lightRgb(dev);
    const pct = Math.max(15, dev.brightness_pct ?? 80) / 100;
    const coreOp = (0.24 + pct * 0.34).toFixed(2);
    const midOp = (0.09 + pct * 0.16).toFixed(2);
    const gid = `lg_${gIdx++}`;
    grads.push(`
      <radialGradient id="${gid}" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="rgb(${r},${g},${b})" stop-opacity="${coreOp}" />
        <stop offset="48%" stop-color="rgb(${r},${g},${b})" stop-opacity="${midOp}" />
        <stop offset="100%" stop-color="rgb(${r},${g},${b})" stop-opacity="0" />
      </radialGradient>
    `);
    if (pos.kind === 'string_lights') {
      pools.push(`<ellipse class="fp-glow" cx="${pos.x}" cy="${pos.y + 12}" rx="230" ry="58" fill="url(#${gid})" />`);
    } else if (pos.kind === 'led_strip') {
      pools.push(`<ellipse class="fp-glow" cx="${pos.x}" cy="${pos.y + 6}" rx="94" ry="38" fill="url(#${gid})" />`);
    } else if (pos.kind === 'shelf_strip') {
      pools.push(`<ellipse class="fp-glow" cx="${pos.x - 4}" cy="${pos.y}" rx="48" ry="68" fill="url(#${gid})" />`);
    } else {
      const baseR = pos.kind === 'chandelier' ? 88 : (pos.kind === 'floor_lamp' || pos.kind === 'ceiling_light' ? 84 : 66);
      pools.push(`<circle class="fp-glow" cx="${pos.x}" cy="${pos.y}" r="${Math.round(baseR * (0.76 + 0.34 * pct))}" fill="url(#${gid})" />`);
    }
  }
  defs.innerHTML = grads.join('');
  layer.innerHTML = pools.join('');
}

// Render each distinctive fixture SVG graphic.
function renderFixtureSvg(eid, pos, dev) {
  const isOn = ['on', 'playing', 'cleaning', 'home'].includes(dev.state);
  const changed = lastChanged.has(eid);
  const inspected = lastInspected.has(eid) || lastSpoken.has(eid);

  const ringRadius = pos.kind === 'string_lights' ? 0 : (pos.kind === 'tv' ? 38 : 24);
  let statusRing = '';
  if (changed && ringRadius) {
    statusRing = `<circle class="anim-changed" cx="0" cy="0" r="${ringRadius}" fill="none" stroke="#3fb950" stroke-width="2.4" />`;
  } else if (inspected && ringRadius) {
    statusRing = `<circle class="anim-inspected" cx="0" cy="0" r="${ringRadius}" fill="none" stroke="#f0b44c" stroke-width="2" stroke-dasharray="6 4" />`;
  }

  let graphic = '';
  const [lr, lg, lb] = dev.domain === 'light' ? lightRgb(dev) : [255, 212, 132];
  const lCol = `rgb(${lr},${lg},${lb})`;
  const offFill = '#1e2c44';
  const offStroke = '#496085';

  if (pos.kind === 'string_lights') {
    const bulbs = [-180, -135, -90, -45, 0, 45, 90, 135, 180].map((bx, i) => {
      const sag = Math.round(Math.sin((i / 8) * Math.PI) * 10);
      return `<circle cx="${bx}" cy="${sag}" r="${isOn ? 5.5 : 4.2}" fill="${isOn ? lCol : offFill}" stroke="${isOn ? '#fff4d6' : offStroke}" stroke-width="1.3" />`;
    }).join('');
    const hi = changed ? `<rect x="-198" y="-14" width="396" height="36" rx="14" fill="none" stroke="#3fb950" stroke-width="2" stroke-dasharray="6 3" />` : '';
    graphic = `
      ${hi}
      <path d="M -190 -2 Q 0 22 190 -2" fill="none" stroke="${isOn ? 'rgba(255,220,150,0.55)' : '#445878'}" stroke-width="1.6" />
      ${bulbs}
      <rect class="fp-hover-ring" x="-196" y="-12" width="392" height="32" rx="12" fill="none" stroke="#58a6ff" stroke-width="1.5" />
    `;
  } else if (pos.kind === 'led_strip') {
    graphic = `
      <rect x="-56" y="-5" width="112" height="8" rx="4" fill="${isOn ? lCol : offFill}" stroke="${isOn ? '#ffffff' : offStroke}" stroke-width="1.2" opacity="${isOn ? 0.95 : 0.7}" />
      ${changed ? `<rect x="-62" y="-10" width="124" height="18" rx="8" fill="none" stroke="#3fb950" stroke-width="2" />` : ''}
      <rect class="fp-hover-ring" x="-60" y="-9" width="120" height="16" rx="7" fill="none" stroke="#58a6ff" stroke-width="1.4" />
    `;
  } else if (pos.kind === 'shelf_strip') {
    graphic = `
      <rect x="-5" y="-36" width="9" height="72" rx="4.5" fill="${isOn ? lCol : offFill}" stroke="${isOn ? '#ffffff' : offStroke}" stroke-width="1.2" />
      ${changed ? `<rect x="-11" y="-42" width="21" height="84" rx="9" fill="none" stroke="#3fb950" stroke-width="2" />` : ''}
      <rect class="fp-hover-ring" x="-9" y="-40" width="17" height="80" rx="8" fill="none" stroke="#58a6ff" stroke-width="1.4" />
    `;
  } else if (pos.kind === 'chandelier') {
    const arms = [0, 60, 120, 180, 240, 300].map(deg => {
      const rad = deg * Math.PI / 180;
      const ax = (Math.cos(rad) * 14).toFixed(1);
      const ay = (Math.sin(rad) * 14).toFixed(1);
      return `<line x1="0" y1="0" x2="${ax}" y2="${ay}" stroke="${isOn ? lCol : offStroke}" stroke-width="1.6" />
              <circle cx="${ax}" cy="${ay}" r="3.4" fill="${isOn ? lCol : offFill}" stroke="${isOn ? '#fff' : offStroke}" stroke-width="1" />`;
    }).join('');
    graphic = `${arms}<circle cx="0" cy="0" r="5" fill="${isOn ? '#fff7e0' : offFill}" stroke="${isOn ? lCol : offStroke}" stroke-width="1.4" />`;
  } else if (pos.kind === 'floor_lamp' || pos.kind === 'desk_lamp' || pos.kind === 'table_lamp' || pos.kind === 'nightstand') {
    const rOuter = pos.kind === 'floor_lamp' ? 14 : 11;
    graphic = `
      <circle cx="0" cy="0" r="${rOuter}" fill="${isOn ? lCol : offFill}" stroke="${isOn ? '#fff7e6' : offStroke}" stroke-width="1.8" />
      <circle cx="0" cy="0" r="${Math.round(rOuter * 0.44)}" fill="${isOn ? '#ffffff' : '#2d4163'}" opacity="${isOn ? 0.92 : 0.8}" />
      ${pos.kind === 'desk_lamp' ? `<path d="M -10 10 L -15 16" stroke="${isOn ? lCol : offStroke}" stroke-width="2.4" stroke-linecap="round" />` : ''}
    `;
  } else if (pos.kind === 'spotlight' || pos.kind === 'ceiling_light' || pos.kind === 'vanity_bulb' || pos.kind === 'shower_light') {
    const r = pos.kind === 'ceiling_light' ? 12 : 9.5;
    graphic = `
      <circle cx="0" cy="0" r="${r + 2.5}" fill="#0c1424" stroke="${isOn ? lCol : '#3b5070'}" stroke-width="1.4" />
      <circle cx="0" cy="0" r="${r - 1}" fill="${isOn ? lCol : offFill}" />
      ${isOn ? `<circle cx="0" cy="0" r="3.5" fill="#ffffff" opacity="0.88" />` : ''}
    `;
  } else if (pos.kind === 'tv') {
    const playing = dev.state === 'playing';
    const paused = dev.state === 'paused';
    const active = playing || paused || dev.state === 'idle' || dev.state === 'on';
    const brand = appBrandColor(dev.app_name || dev.source);
    const label = playing ? (dev.app_name || dev.source || 'PLAYING') : (paused ? 'PAUSED' : (active ? 'IDLE' : 'OFF'));
    graphic = `
      <rect x="-48" y="-12" width="96" height="26" rx="5" fill="${active ? '#122138' : '#0f1726'}" stroke="${playing ? brand : (paused ? '#f0b44c' : '#4a6185')}" stroke-width="2" />
      ${playing ? `<rect x="-44" y="-8" width="88" height="18" rx="3" fill="${brand}" opacity="0.24" />` : ''}
      ${paused ? `<rect x="-7" y="-5" width="4.5" height="12" rx="1" fill="#f0b44c" /><rect x="2.5" y="-5" width="4.5" height="12" rx="1" fill="#f0b44c" />` :
        `<text x="0" y="4.5" text-anchor="middle" font-size="9" font-weight="700" fill="${playing ? '#ffffff' : '#7b92b5'}" letter-spacing="0.6">${esc(label.slice(0, 12))}</text>`}
      <line x1="-18" y1="18" x2="18" y2="18" stroke="#4a6185" stroke-width="2.2" stroke-linecap="round" />
    `;
  } else if (pos.kind === 'speaker') {
    const playing = dev.state === 'playing';
    const brand = appBrandColor(dev.app_name);
    graphic = `
      ${playing ? `<circle class="anim-wave-1" cx="0" cy="0" r="18" fill="none" stroke="${brand}" stroke-width="1.6" />
                   <circle class="anim-wave-2" cx="0" cy="0" r="18" fill="none" stroke="${brand}" stroke-width="1.4" />` : ''}
      <rect x="-12" y="-15" width="24" height="30" rx="7" fill="${playing ? '#14293d' : '#141e30'}" stroke="${playing ? brand : offStroke}" stroke-width="1.8" />
      <circle cx="0" cy="-5" r="3" fill="${playing ? brand : '#465c80'}" />
      <circle cx="0" cy="6" r="5.5" fill="none" stroke="${playing ? '#bfe9ff' : '#465c80'}" stroke-width="1.6" />
      ${playing && dev.app_name ? `<text x="0" y="27" text-anchor="middle" font-size="8.5" font-weight="700" fill="${brand}">${esc(dev.app_name)}</text>` : ''}
    `;
  } else if (pos.kind === 'humidifier') {
    const humPct = dev.humidity != null ? `${dev.humidity}%` : '';
    graphic = `
      ${isOn ? `
        <path class="anim-mist-1" d="M -5 -16 Q -7 -23 -3 -28" fill="none" stroke="#39d0d8" stroke-width="1.7" stroke-linecap="round" />
        <path class="anim-mist-2" d="M 0 -17 Q 3 -25 0 -31" fill="none" stroke="#7feaf0" stroke-width="1.7" stroke-linecap="round" />
        <path class="anim-mist-3" d="M 5 -16 Q 7 -23 3 -28" fill="none" stroke="#39d0d8" stroke-width="1.7" stroke-linecap="round" />
      ` : ''}
      <rect x="-14" y="-14" width="28" height="28" rx="9" fill="${isOn ? '#112a38' : '#141e30'}" stroke="${isOn ? '#39d0d8' : offStroke}" stroke-width="1.8" />
      <path d="M 0 -6 C 4 -1 6 2 6 5 A 6 6 0 1 1 -6 5 C -6 2 -4 -1 0 -6 Z" fill="${isOn ? '#39d0d8' : '#3a4f70'}" />
      ${humPct ? `<text x="0" y="26" text-anchor="middle" font-size="9" font-weight="700" fill="${isOn ? '#7feaf0' : '#647999'}">${esc(humPct)}</text>` : ''}
    `;
  } else if (pos.kind === 'coffee') {
    graphic = `
      ${isOn ? `
        <path class="anim-mist-1" d="M -4 -15 Q -7 -22 -3 -27" fill="none" stroke="#f0b44c" stroke-width="1.6" stroke-linecap="round" />
        <path class="anim-mist-2" d="M 3 -15 Q 6 -22 2 -27" fill="none" stroke="#ffd88a" stroke-width="1.6" stroke-linecap="round" />
      ` : ''}
      <rect x="-13" y="-13" width="26" height="26" rx="6" fill="${isOn ? '#2d2116' : '#141e30'}" stroke="${isOn ? '#f0b44c' : offStroke}" stroke-width="1.8" />
      <rect x="-7" y="-5" width="11" height="12" rx="2.5" fill="${isOn ? '#d98a36' : '#3b4f70'}" />
      <path d="M 4 -2 H 8 A 3 3 0 0 1 8 5 H 4" fill="none" stroke="${isOn ? '#f0b44c' : '#4a6082'}" stroke-width="1.7" />
    `;
  } else if (pos.kind === 'camera') {
    // Active = green field-of-view cone pointing onto patio; Off = privacy mode with red slash.
    graphic = `
      ${isOn
        ? `<path d="M -8 -2 L -86 -48 L -86 24 Z" fill="rgba(63,185,80,0.16)" stroke="rgba(63,185,80,0.38)" stroke-width="1" stroke-dasharray="4 3" style="pointer-events:none" />`
        : `<line x1="-14" y1="-12" x2="14" y2="12" stroke="#f85149" stroke-width="2.2" stroke-linecap="round" />`}
      <rect x="-13" y="-9" width="22" height="18" rx="4" fill="${isOn ? '#12291c' : '#26141a'}" stroke="${isOn ? '#3fb950' : '#f85149'}" stroke-width="1.8" />
      <circle cx="-4" cy="0" r="4.5" fill="${isOn ? '#3fb950' : '#6e343c'}" />
      <circle cx="5" cy="-4" r="2" fill="${isOn ? '#7ee787' : '#f85149'}" />
    `;
  } else if (pos.kind === 'vacuum') {
    const cleaning = dev.state === 'cleaning';
    graphic = `
      ${cleaning ? `<circle class="anim-vac-spin" cx="0" cy="0" r="21" fill="none" stroke="#58a6ff" stroke-width="1.8" stroke-dasharray="8 6" />` : ''}
      <circle cx="0" cy="0" r="15" fill="${cleaning ? '#152c4a' : '#162033'}" stroke="${cleaning ? '#58a6ff' : offStroke}" stroke-width="2" />
      <circle cx="0" cy="0" r="6" fill="${cleaning ? '#58a6ff' : '#3d5273'}" />
      <rect x="-4" y="-12" width="8" height="3" rx="1.5" fill="${cleaning ? '#9cd1ff' : '#60779c'}" />
    `;
  }

  const hoverRing = ringRadius ? `<circle class="fp-hover-ring" cx="0" cy="0" r="${ringRadius - 2}" fill="none" stroke="#58a6ff" stroke-width="1.5" />` : '';
  const extraCls = pos.kind === 'vacuum' ? ' fp-vacuum-mover' : '';
  const coords = pos.kind === 'vacuum' ? vacuumCoords(dev) : pos;

  return `
    <g class="fp-device${extraCls}" data-eid="${esc(eid)}" transform="translate(${coords.x}, ${coords.y})"
       onclick="toggleDevice('${esc(eid)}')"
       onmouseenter="showTooltip(event, '${esc(eid)}')"
       onmousemove="moveTooltip(event)"
       onmouseleave="hideTooltip()">
      ${statusRing}
      ${hoverRing}
      ${graphic}
    </g>
  `;
}

// Render all physical room fixtures onto the floorplan.
function renderDevices() {
  const layer = document.getElementById('fpDevices');
  const nodes = [];
  const placed = new Set();

  for (const [eid, pos] of Object.entries(DEVICE_LAYOUT)) {
    const dev = deviceMap[eid];
    if (!dev) continue;
    placed.add(eid);
    nodes.push(renderFixtureSvg(eid, pos, dev));
  }
  layer.innerHTML = nodes.join('');

  // Render any extra non-demo physical devices in the overflow bar (graceful custom-catalog fallback).
  const extras = Object.values(deviceMap).filter(
    d => !placed.has(d.entity_id) && !d.is_group && !['weather', 'scene'].includes(d.domain) && d.entity_id !== 'switch.night_mode'
  );
  const bar = document.getElementById('overflowBar');
  if (extras.length) {
    bar.style.display = 'flex';
    bar.innerHTML = extras.map(d => `<span class="pill">${esc(d.friendly_name)}: ${esc(d.state)}</span>`).join('');
  } else {
    bar.style.display = 'none';
  }
}

// Render Weather, Live Timers, Night Mode, and Scenes cleanly in the Sky / Ambient Courtyard strip.
function renderAmbientHud() {
  const layer = document.getElementById('fpAmbientHud');
  const weather = deviceMap['weather.home_weather'];
  const night = deviceMap['switch.night_mode'];
  const nightOn = night && night.state === 'on';

  const skyBg = document.getElementById('skyBackdrop');
  if (skyBg) skyBg.setAttribute('fill', nightOn ? 'url(#skyNight)' : 'url(#skyDay)');

  // 1. Weather tile (x=564..748)
  const temp = weather && weather.temperature != null ? `${weather.temperature}°C` : '—';
  const cond = weather ? String(weather.state || 'clear') : 'clear';
  const wChanged = lastChanged.has('weather.home_weather') || lastSpoken.has('weather.home_weather') || lastInspected.has('weather.home_weather');
  const isSunny = /sun|clear/i.test(cond);
  const isRain = /rain|shower|storm/i.test(cond);
  const wIcon = isSunny
    ? `<circle cx="598" cy="74" r="14" fill="#f5c156" /><circle cx="598" cy="74" r="21" fill="rgba(245,193,86,0.18)" />`
    : `<ellipse cx="596" cy="78" rx="18" ry="10" fill="#7c96bd" /><circle cx="590" cy="70" r="10" fill="#9bb4d9" />${isRain ? '<line x1="590" y1="92" x2="587" y2="100" stroke="#58a6ff" stroke-width="2" /><line x1="600" y1="92" x2="597" y2="100" stroke="#58a6ff" stroke-width="2" />' : ''}`;

  const weatherSvg = `
    <g class="fp-device" onmouseenter="showTooltip(event, 'weather.home_weather')" onmousemove="moveTooltip(event)" onmouseleave="hideTooltip()">
      <rect x="564" y="32" width="188" height="96" rx="10" fill="rgba(16,26,44,0.72)" stroke="${wChanged ? '#bc8cff' : '#263a5c'}" stroke-width="${wChanged ? 2 : 1.2}" />
      <text x="578" y="49" font-size="9.5" font-weight="700" letter-spacing="1.2" fill="#6f87ab">OUTDOOR WEATHER</text>
      ${wIcon}
      <text x="632" y="80" font-size="23" font-weight="700" fill="#eef3fc">${esc(temp)}</text>
      <text x="632" y="99" font-size="11" fill="#8fa3c2">${esc(cond)}</text>
    </g>
  `;

  // 2. Live Timers tile (x=766..938)
  const elapsed = (Date.now() - timerSyncedAt) / 1000;
  const liveTimers = activeTimers.map(t => ({ ...t, rem: Math.max(0, Math.round(t.remaining_sec - elapsed)) }));
  const hasTimer = liveTimers.length > 0;
  const timerMain = hasTimer ? formatClock(liveTimers[0].rem) : 'Idle';
  const timerSub = hasTimer
    ? (liveTimers.length > 1 ? `+${liveTimers.length - 1} more · due ${liveTimers[0].due_label}` : `Active · due ${liveTimers[0].due_label}`)
    : 'Ask to set a timer';

  const timerSvg = `
    <g>
      <rect x="766" y="32" width="168" height="96" rx="10" fill="${hasTimer ? 'rgba(20,44,58,0.85)' : 'rgba(16,26,44,0.65)'}" stroke="${hasTimer ? '#39d0d8' : '#263a5c'}" stroke-width="${hasTimer ? 2 : 1.2}" />
      <text x="780" y="49" font-size="9.5" font-weight="700" letter-spacing="1.2" fill="${hasTimer ? '#39d0d8' : '#6f87ab'}">VOICE TIMERS</text>
      <circle cx="792" cy="80" r="13" fill="none" stroke="${hasTimer ? '#39d0d8' : '#42597c'}" stroke-width="2" />
      <path d="M 792 73 V 80 L 797 83" fill="none" stroke="${hasTimer ? '#9bf5fa' : '#5e769c'}" stroke-width="2" stroke-linecap="round" />
      <text id="timerClockText" x="815" y="83" font-size="${hasTimer ? 20 : 14}" font-weight="700" fill="${hasTimer ? '#e8feff' : '#6c82a3'}" font-family="ui-monospace, Menlo, monospace">${esc(timerMain)}</text>
      <text x="815" y="101" font-size="10" fill="#8fa3c2">${esc(timerSub)}</text>
    </g>
  `;

  // 3. Night Mode & Scenes tile (x=948..1124)
  const scenes = [
    { eid: 'scene.movie_night',    label: 'Movie Night',    y: 78 },
    { eid: 'scene.bright_morning', label: 'Bright Morning', y: 97 },
    { eid: 'scene.cozy_evening',   label: 'Cozy Evening',   y: 116 },
  ];
  const nightStroke = lastChanged.has('switch.night_mode') ? '#3fb950' : (nightOn ? '#bc8cff' : '#31486b');
  const scenesSvg = `
    <g>
      <rect x="948" y="32" width="176" height="96" rx="10" fill="rgba(16,26,44,0.72)" stroke="#263a5c" stroke-width="1.2" />
      <g class="fp-device" onclick="toggleDevice('switch.night_mode')" onmouseenter="showTooltip(event, 'switch.night_mode')" onmousemove="moveTooltip(event)" onmouseleave="hideTooltip()">
        <rect x="958" y="40" width="156" height="24" rx="6" fill="${nightOn ? 'rgba(188,140,255,0.22)' : 'rgba(28,40,62,0.85)'}" stroke="${nightStroke}" stroke-width="1.4" />
        <text x="970" y="55.5" font-size="10.5" font-weight="700" fill="${nightOn ? '#e4d1ff' : '#8fa3c2'}">☾ Night Mode</text>
        <text x="1104" y="55.5" text-anchor="end" font-size="10" font-weight="700" fill="${nightOn ? '#bc8cff' : '#5c7090'}">${nightOn ? 'ON' : 'OFF'}</text>
      </g>
      ${scenes.map(s => {
        const hit = lastChanged.has(s.eid);
        return `
          <g class="fp-device" onclick="toggleDevice('${s.eid}')" onmouseenter="showTooltip(event, '${s.eid}')" onmousemove="moveTooltip(event)" onmouseleave="hideTooltip()">
            <circle cx="966" cy="${s.y - 3.5}" r="3.2" fill="${hit ? '#3fb950' : '#4a6288'}" />
            <text x="976" y="${s.y}" font-size="10" fill="${hit ? '#a6f4b4' : '#8fa3c2'}" font-weight="${hit ? 700 : 500}">${esc(s.label)}</text>
            ${hit ? `<text x="1114" y="${s.y}" text-anchor="end" font-size="9" font-weight="700" fill="#3fb950">ACTIVE</text>` : ''}
          </g>
        `;
      }).join('')}
    </g>
  `;

  layer.innerHTML = weatherSvg + timerSvg + scenesSvg;
}

// Compact summary string for floating callouts on modified/queried devices.
function shortCalloutText(eid, dev) {
  const name = (DEVICE_LAYOUT[eid] && DEVICE_LAYOUT[eid].short) || dev.friendly_name;
  if (dev.domain === 'light') {
    if (dev.state !== 'on') return `${name} · Off`;
    const parts = [name];
    if (dev.brightness_pct != null) parts.push(`${dev.brightness_pct}%`);
    if (dev.color_temp_kelvin) parts.push(`${dev.color_temp_kelvin}K`);
    return parts.join(' · ');
  }
  if (dev.domain === 'media_player') {
    if (dev.state === 'playing') {
      const what = dev.media_search_query || dev.media_title || dev.app_name || 'Playing';
      const raw = `${name} · ▶ ${what}`;
      return raw.length > 26 ? raw.slice(0, 25).trimEnd() + '…' : raw;
    }
    return `${name} · ${dev.state}`;
  }
  if (dev.domain === 'humidifier') {
    return dev.state === 'on' && dev.humidity != null ? `${name} · ${dev.humidity}%` : `${name} · ${dev.state}`;
  }
  if (dev.domain === 'switch' && eid.includes('camera')) {
    return `${name} · ${dev.state === 'on' ? 'Active' : 'Privacy'}`;
  }
  if (dev.domain === 'vacuum') {
    const areas = (dev.cleaning_areas || []).join(', ');
    return areas ? `Vacuum · ${areas}` : `Vacuum · ${dev.state}`;
  }
  return `${name} · ${dev.state}`;
}

// Render crisp floating callout pills for recently changed (or status-queried) fixtures.
function renderCallouts() {
  const layer = document.getElementById('fpCallouts');
  const targets = [...lastChanged].filter(eid => DEVICE_LAYOUT[eid] && deviceMap[eid]);

  // If no state changed, highlight a spoken/queried entity (e.g. "is the patio camera paused?").
  if (!targets.length) {
    for (const eid of lastSpoken) {
      if (DEVICE_LAYOUT[eid] && deviceMap[eid]) targets.push(eid);
    }
  }
  if (!targets.length) { layer.innerHTML = ''; return; }

  // Group multi-bulb changes inside the same room (>= 3 lights) into one clean room callout.
  const byRoomLights = {};
  const singleTargets = [];
  for (const eid of targets) {
    const dev = deviceMap[eid];
    const pos = DEVICE_LAYOUT[eid];
    if (dev.domain === 'light') {
      (byRoomLights[pos.room] = byRoomLights[pos.room] || []).push(eid);
    } else {
      singleTargets.push(eid);
    }
  }

  const pills = [];
  for (const [roomKey, eids] of Object.entries(byRoomLights)) {
    if (eids.length >= 3 && ROOMS_GEO[roomKey]) {
      const sample = deviceMap[eids[0]];
      const r = ROOMS_GEO[roomKey];
      const text = sample.state === 'on'
        ? `${r.name.replace(/\b\w+/g, w => w[0] + w.slice(1).toLowerCase())} Lights · ${sample.brightness_pct ?? 100}%`
        : `${r.name} Lights · Off`;
      pills.push({ x: r.cx, y: r.cy - 4, text, color: '#3fb950' });
    } else {
      singleTargets.push(...eids);
    }
  }

  for (const eid of singleTargets) {
    const dev = deviceMap[eid];
    const pos = DEVICE_LAYOUT[eid];
    const coords = pos.kind === 'vacuum' ? vacuumCoords(dev) : pos;
    const isChanged = lastChanged.has(eid);
    const offsetY = coords.y < 205 ? 36 : -32;
    pills.push({
      x: coords.x,
      y: coords.y + offsetY,
      text: shortCalloutText(eid, dev),
      color: isChanged ? '#3fb950' : '#bc8cff',
    });
  }

  layer.innerHTML = pills.map(p => {
    const w = Math.max(94, Math.min(208, p.text.length * 6.8 + 20));
    const cx = Math.max(w / 2 + 12, Math.min(1148 - w / 2, p.x));
    const cy = Math.max(24, Math.min(486, p.y));
    return `
      <g transform="translate(${cx}, ${cy})" style="pointer-events:none;">
        <g class="callout-group">
          <rect x="${-w / 2}" y="-13" width="${w}" height="24" rx="12" fill="rgba(8,14,25,0.95)" stroke="${p.color}" stroke-width="1.6" />
          <text x="0" y="3" text-anchor="middle" font-size="10.5" font-weight="700" fill="#eef3fc">${esc(p.text)}</text>
        </g>
      </g>
    `;
  }).join('');
}

function renderAllFloorplan() {
  renderLightPools();
  renderDevices();
  renderAmbientHud();
  renderCallouts();
}

function ingestState(rooms, timers) {
  deviceMap = {};
  for (const r of (rooms || [])) {
    for (const d of (r.devices || [])) {
      deviceMap[d.entity_id] = d;
    }
  }
  if (timers !== undefined) {
    activeTimers = timers || [];
    timerSyncedAt = Date.now();
  }
  renderAllFloorplan();
}

// Hover tooltip showing full device attributes.
function showTooltip(evt, eid) {
  const dev = deviceMap[eid];
  if (!dev) return;
  const lines = [`State: <strong>${esc(dev.state)}</strong>`];
  if (dev.brightness_pct != null && dev.state === 'on') lines.push(`Brightness: ${dev.brightness_pct}%`);
  if (dev.color_temp_kelvin && dev.state === 'on') lines.push(`Color Temp: ${dev.color_temp_kelvin}K`);
  if (dev.rgb_color && dev.state === 'on') lines.push(`RGB: (${dev.rgb_color.join(', ')})`);
  if (dev.app_name) lines.push(`App: ${esc(dev.app_name)}`);
  if (dev.media_search_query || dev.media_title) lines.push(`Media: "${esc(dev.media_search_query || dev.media_title)}"`);
  if (dev.volume_pct != null) lines.push(`Volume: ${dev.volume_pct}%`);
  if (dev.humidity != null) lines.push(`Target Humidity: ${dev.humidity}%${dev.mode ? ' (' + esc(dev.mode) + ')' : ''}`);
  if (dev.temperature != null) lines.push(`Temperature: ${dev.temperature}°C`);
  if (dev.cleaning_areas && dev.cleaning_areas.length) lines.push(`Cleaning: ${esc(dev.cleaning_areas.join(', '))}`);

  const tip = document.getElementById('tooltip');
  const canToggle = dev.domain !== 'weather';
  tip.innerHTML = `
    <div class="tooltip-title">${esc(dev.friendly_name)}</div>
    <div class="tooltip-meta">${lines.join('<br/>')}</div>
    ${canToggle ? '<div class="tooltip-cta">Click to toggle manually</div>' : ''}
  `;
  tip.style.display = 'block';
  moveTooltip(evt);
}

function moveTooltip(evt) {
  const tip = document.getElementById('tooltip');
  if (tip.style.display !== 'block') return;
  const x = Math.min(window.innerWidth - tip.offsetWidth - 14, evt.clientX + 14);
  const y = Math.min(window.innerHeight - tip.offsetHeight - 14, evt.clientY + 14);
  tip.style.left = `${Math.max(10, x)}px`;
  tip.style.top = `${Math.max(10, y)}px`;
}

function hideTooltip() {
  document.getElementById('tooltip').style.display = 'none';
}

function renderPresets() {
  const el = document.getElementById('presets');
  const chips = PRESETS.map(([label, text], i) => {
    const shortLabel = SHORT_PRESET_LABELS[label] || label;
    const cls = i === activePresetIdx ? 'preset-chip active-chip' : 'preset-chip';
    return `<button class="${cls}" title="${esc(text)}" onclick="pickPreset(${i})">${esc(shortLabel)}</button>`;
  }).join('');
  el.innerHTML = `<span class="presets-label">Presets</span>${chips}`;
}

function pickPreset(idx) {
  activePresetIdx = idx;
  renderPresets();
  document.getElementById('cmdInput').value = PRESETS[idx][1];
  runCmd();
}

function applyModeUi(mode, usingMock) {
  const badge = document.getElementById('modeBadge');
  badge.textContent = usingMock
    ? `${mode === 'cascade' ? 'Cascade' : 'Agentic'} · Rule Fallback`
    : `${mode === 'cascade' ? '3-Stage Cascade' : 'Agentic Loop'} · ONNX OpenVINO`;
  badge.className = 'pill ' + (usingMock ? 'warn' : 'ok');
  document.getElementById('btnModeAgentic').classList.toggle('active', mode !== 'cascade');
  document.getElementById('btnModeCascade').classList.toggle('active', mode === 'cascade');
  document.getElementById('hdrArch').textContent = mode === 'cascade'
    ? 'TriggerGate → EntitySelector → ActionSelector / ReadoutSelector'
    : 'TriggerGate → StepPlanner ↔ ParamSelector / ReadoutSelector';
}

async function switchMode(mode) {
  const res = await fetch('/api/mode', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({mode}),
  }).then(r => r.json());
  if (!res.error) applyModeUi(res.harness_mode, res.using_mock_models);
}

async function toggleDevice(eid) {
  const res = await fetch('/api/toggle', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({entity_id: eid}),
  }).then(r => r.json());
  if (res.error) return;
  lastChanged = new Set([eid]);
  lastInspected = new Set();
  lastSpoken = new Set();
  ingestState(res.rooms, res.timers);
  document.getElementById('changedBadge').textContent = `Manual toggle: ${shortEntityName(eid)}`;
}

async function loadState() {
  const res = await fetch('/api/state').then(r => r.json());
  applyModeUi(res.harness_mode || 'agentic', res.using_mock_models);
  ingestState(res.rooms, res.timers);
}

async function resetHome() {
  activePresetIdx = -1;
  renderPresets();
  lastChanged = new Set();
  lastInspected = new Set();
  lastSpoken = new Set();
  const res = await fetch('/api/reset', {method: 'POST'}).then(r => r.json());
  ingestState(res.rooms, res.timers);
  document.getElementById('changedBadge').textContent = 'Home reset';
  document.getElementById('hdrLatency').textContent = '— ms';
  document.getElementById('traceBox').innerHTML = '<span class="trace-idle">Simulated home reset. Pick a preset chip or type a voice command.</span>';
  document.getElementById('replyArea').innerHTML = '';
}

function shortEntityName(eid) {
  if (!eid) return '';
  if (DEVICE_LAYOUT[eid]) return DEVICE_LAYOUT[eid].short;
  if (deviceMap[eid]) return deviceMap[eid].friendly_name;
  return eid.includes('.') ? eid.split('.', 2)[1].replace(/_/g, ' ') : eid;
}

async function runCmd() {
  const input = document.getElementById('cmdInput');
  const btn = document.getElementById('runBtn');
  const cmd = input.value.trim();
  if (!cmd) return;
  btn.disabled = true;
  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({command: cmd}),
    }).then(r => r.json());
    const t = res.turn;

    // Collect changed, inspected (get_state), and spoken (speak_state) entities for floorplan feedback.
    const diffEntries = Object.entries(t.state_diff || {});
    lastChanged = new Set(diffEntries.map(([eid]) => eid));
    lastInspected = new Set(t.steps.filter(s => s.op === 'get_state' && s.entity_id).map(s => s.entity_id));
    lastSpoken = new Set(t.steps.filter(s => s.op === 'speak_state' && s.entity_id).map(s => s.entity_id));
    ingestState(res.rooms, res.timers);

    document.getElementById('hdrLatency').textContent = `${t.total_ms.toFixed(1)} ms`;
    const timerAdded = (res.timers || []).length > 0 && t.steps.some(s => s.entity_id === 'harness.timer');
    const modCount = lastChanged.size + (timerAdded ? 1 : 0);
    document.getElementById('changedBadge').textContent = modCount
      ? `${modCount} updated · ${t.total_ms.toFixed(1)} ms`
      : (t.trigger_action === 'accidental' ? 'Ignored accidental wake' : `Read-only · ${t.total_ms.toFixed(1)} ms`);

    // Render horizontal agent step chain.
    const pills = [
      `<span class="trace-pill trigger"><span class="trace-tag">trigger</span>${esc(t.trigger_action)} <span class="trace-dim">${t.trigger_ms.toFixed(1)}ms</span></span>`,
      ...t.steps.map(s => {
        const tgt = s.entity_id ? ` ${esc(shortEntityName(s.entity_id))}` : '';
        return `<span class="trace-pill ${esc(s.op)}"><span class="trace-tag">${esc(s.op)}</span>${tgt}</span>`;
      }),
    ];
    document.getElementById('traceBox').innerHTML = pills.join('<span class="trace-arrow">→</span>');

    document.getElementById('replyArea').innerHTML = t.reply
      ? `<div class="reply-pill"><strong>Reply:</strong> <span>${esc(t.reply)}</span></div>`
      : (t.trigger_action === 'accidental'
        ? `<span class="pill warn">Dropped silently</span>`
        : `<span class="silent-pill">Executed silently</span>`);
  } finally {
    btn.disabled = false;
  }
}

// Tick active timer countdown smoothly every second.
setInterval(() => {
  if (!activeTimers.length) return;
  const elapsed = (Date.now() - timerSyncedAt) / 1000;
  const rem = Math.max(0, Math.round(activeTimers[0].remaining_sec - elapsed));
  const el = document.getElementById('timerClockText');
  if (el) el.textContent = formatClock(rem);
}, 1000);

renderStaticBlueprint();
renderPresets();
loadState();
</script>
</body>
</html>
"""


def create_web_app(session: DemoSession) -> web.Application:
    """Create the aiohttp application serving the interactive smart-home simulator UI and JSON API."""
    app = web.Application()
    html_page = _HTML_TEMPLATE.replace("__PRESETS_JSON__", json.dumps(list(SHOWCASE_PRESETS)))

    async def index(_request: web.Request) -> web.Response:
        return web.Response(text=html_page, content_type="text/html")

    async def health(_request: web.Request) -> web.Response:
        return web.json_response(
            {"ok": True, "harness_mode": session.mode, "using_mock_models": session.using_mock_models}
        )

    async def state(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "rooms": session.snapshot_rooms(),
                "timers": session.snapshot_timers(),
                "harness_mode": session.mode,
                "using_mock_models": session.using_mock_models,
            }
        )

    async def set_mode(request: web.Request) -> web.Response:
        body: dict[str, Any] = await request.json()
        mode = str(body.get("mode") or "").strip().lower()
        if mode not in ("agentic", "cascade"):
            return web.json_response({"error": "mode must be 'agentic' or 'cascade'"}, status=400)
        session.set_mode(mode)
        return web.json_response(
            {"harness_mode": session.mode, "using_mock_models": session.using_mock_models}
        )

    async def reset(_request: web.Request) -> web.Response:
        session.reset()
        return web.json_response(
            {
                "rooms": session.snapshot_rooms(),
                "timers": session.snapshot_timers(),
                "harness_mode": session.mode,
                "using_mock_models": session.using_mock_models,
            }
        )

    async def toggle(request: web.Request) -> web.Response:
        body: dict[str, Any] = await request.json()
        entity_id = str(body.get("entity_id") or "").strip()
        if not entity_id:
            return web.json_response({"error": "entity_id is required"}, status=400)
        try:
            updated = await session.toggle_entity(entity_id)
        except (KeyError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(
            {
                "entity_id": entity_id,
                "state": updated,
                "rooms": session.snapshot_rooms(),
                "timers": session.snapshot_timers(),
            }
        )

    async def run_cmd(request: web.Request) -> web.Response:
        body: dict[str, Any] = await request.json()
        command = str(body.get("command") or "").strip()
        if not command:
            return web.json_response({"error": "command is required"}, status=400)
        turn = await session.run_command(command)
        return web.json_response(
            {
                "turn": asdict(turn),
                "rooms": session.snapshot_rooms(),
                "timers": session.snapshot_timers(),
            }
        )

    app.router.add_get("/", index)
    app.router.add_get("/api/health", health)
    app.router.add_get("/api/state", state)
    app.router.add_post("/api/mode", set_mode)
    app.router.add_post("/api/reset", reset)
    app.router.add_post("/api/toggle", toggle)
    app.router.add_post("/api/run", run_cmd)
    return app


def serve_web_demo(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    catalog_path: Path = DEMO_CATALOG_PATH,
    mode: str = "agentic",
    auto_download: bool = False,
) -> None:
    """Start the interactive web simulator server."""
    session = DemoSession(catalog_path=catalog_path, mode=mode, auto_download=auto_download)
    app = create_web_app(session)
    print(f"Serving nano-voice-agent simulator ({mode}) at http://{host}:{port}", flush=True)
    web.run_app(app, host=host, port=port, print=None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the nano-voice-agent interactive web simulator")
    parser.add_argument("--mode", choices=("agentic", "cascade"), default=os.getenv("HARNESS_MODE", "agentic"))
    parser.add_argument("--host", default=os.getenv("NVA_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("NVA_PORT", "7860")))
    parser.add_argument("--catalog", type=Path, default=DEMO_CATALOG_PATH)
    parser.add_argument("--download", action="store_true", default=os.getenv("NVA_AUTO_DOWNLOAD", "") == "1")
    args = parser.parse_args()
    serve_web_demo(host=args.host, port=args.port, catalog_path=args.catalog, mode=args.mode, auto_download=args.download)


if __name__ == "__main__":
    main()
