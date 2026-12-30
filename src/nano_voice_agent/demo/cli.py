"""Zero-hardware CLI REPL and speech replay interface for `nano-voice-agent`."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Any

from nano_voice_agent.config import DEMO_CATALOG_PATH
from nano_voice_agent.entities.entity import Entities
from nano_voice_agent.runtime.agentic.harness import AgenticHarness
from nano_voice_agent.runtime.agentic.set_state import ParamSelectorModel
from nano_voice_agent.runtime.agentic.speak_state import ReadoutSelectorModel
from nano_voice_agent.runtime.agentic.stepper import StepPlannerModel
from nano_voice_agent.runtime.agentic.types import (
    ParamSelectorPrediction,
    ReadoutSelectorPrediction,
    StepPrediction,
    format_agentic_entity_texts,
)
from nano_voice_agent.runtime.cascade.action import ActionSelectorModel
from nano_voice_agent.runtime.cascade.entity import EntitySelectorModel
from nano_voice_agent.runtime.cascade.harness import CascadeHarness
from nano_voice_agent.runtime.cascade.types import (
    ActionPrediction,
    CASCADE_RERANKER_TOP_K,
    EntitySelection,
)
from nano_voice_agent.runtime.hub import ensure_models, resolve_local_model_dir
from nano_voice_agent.runtime.llm import DemoAnswerer
from nano_voice_agent.runtime.trigger.model import TriggerGateModel
from nano_voice_agent.runtime.trigger.types import TriggerPrediction
from nano_voice_agent.runtime.types import Choice, ChoiceAnswer, NoulAnswer, SystemOneResponse
from nano_voice_agent.sim.catalog import HouseCatalog, load_house_catalog, sample_house_episode_state
from nano_voice_agent.sim.ha_sim import SimulatedHATools

SHOWCASE_PRESETS: tuple[tuple[str, str], ...] = (
    ("Direct", "turn on the office desk lamp and make it warm"),
    ("Relative", "make the kitchen lights brighter"),
    ("Conditional", "if the living room TV is on, pause it"),
    ("Compound", "turn off the patio string lights and set the humidifier to 50 percent"),
    ("Status", "is the patio camera paused?"),
    ("Media Query", "play Interstellar soundtrack on Spotify on the living room speaker"),
    ("Timer", "set a 5 minute pasta timer"),
    ("Weather", "what's the weather like right now?"),
    ("Accidental", "oh sorry I wasn't talking to you"),
)


class _RuleMockTrigger:
    """Lightweight offline fallback trigger when ONNX weights are not yet downloaded."""

    name = "mock-trigger"
    model = "rule-fallback"

    def predict(self, state: str, *, turn_end: bool = False) -> TriggerPrediction:
        low = state.lower()
        if any(p in low for p in ("never mind", "sorry", "wasn't talking")):
            return TriggerPrediction(False, "accidental", 0.95, {"accidental": 0.95, "wait": 0.05})
        if turn_end:
            return TriggerPrediction(True, "execute_now", 0.99, {"execute_now": 0.99, "wait": 0.01})
        return TriggerPrediction(False, "wait", 0.90, {"wait": 0.90, "execute_now": 0.10})


class _RuleMockStepPlanner:
    """Deterministic fallback `StepPlanner` for smoke-testing the demo UI without ONNX weights."""

    name = "mock-step-planner"
    model = "rule-fallback"
    context_mode = "compressed"

    def predict(self, context: str, candidates: Any, *, force_terminal: bool = False) -> StepPrediction:
        lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
        has_trace = any(ln.startswith(("S:", "G:", "P:", "E:", "[get]", "[speak]", "[error]")) for ln in lines)
        if force_terminal or has_trace or len(lines) > 2:
            return StepPrediction(op="stop", entity_id=None, confidence=0.99)
        low = context.lower()
        for cand in candidates:
            if cand.can_set and cand.text.split('|', 1)[0].strip().lower() in low:
                return StepPrediction(op="set_state", entity_id=cand.entity_id, confidence=0.92)
        return StepPrediction(op="answer", entity_id=None, confidence=0.80)


class _RuleMockParamSelector:
    """Deterministic fallback `ParamSelector` for smoke-testing the demo UI without ONNX weights."""

    name = "mock-param-selector"
    model = "rule-fallback"
    context_mode = "compressed"

    def predict(self, context: str, questions: Any) -> ParamSelectorPrediction:
        import re

        low = context.lower()
        resp = SystemOneResponse()
        if "include_power" in questions:
            resp["include_power"] = NoulAnswer(noul=True)
            val = "off" if re.search(r"\b(off|shut down|turn off)\b", low) else "on"
            resp["power"] = ChoiceAnswer(choices=[Choice(name=val, confidence=0.95)])
        return ParamSelectorPrediction(response=resp)


class _RuleMockReadoutSelector:
    """Deterministic fallback `ReadoutSelector` for smoke-testing the demo UI without ONNX weights."""

    name = "mock-readout-selector"
    model = "rule-fallback"
    context_mode = "compressed"

    def predict(self, context: str, questions: Any) -> ReadoutSelectorPrediction:
        del context
        resp = SystemOneResponse()
        for q_name in questions:
            resp[q_name] = NoulAnswer(noul=True)
        return ReadoutSelectorPrediction(response=resp)


class _RuleMockEntitySelector:
    """Deterministic fallback Stage 2 entity selector for offline Cascade smoke testing."""

    name = "mock-entity-selector"
    model = "rule-fallback"

    def __init__(self) -> None:
        self._entries: list[tuple[str, str]] = []

    def index_entities(self, entities: Any, area_names: dict[str, str] | None = None) -> None:
        del area_names
        self._entries = [(str(e.id), str(e.friendly_name).lower()) for e in entities]

    def select(self, context: str, *, top_k: int = CASCADE_RERANKER_TOP_K) -> EntitySelection:
        low = context.lower()
        hits: list[str] = []
        scores: dict[str, float] = {}
        for eid, fname in self._entries:
            if fname and fname in low:
                hits.append(eid)
                scores[eid] = 0.92
            elif eid.startswith("weather.") and "weather" in low and not hits:
                hits.append(eid)
                scores[eid] = 0.90
        selected = tuple(hits[:4])
        top = tuple((eid, scores[eid]) for eid in selected[:top_k])
        return EntitySelection(
            entity_ids=selected,
            confidence=scores[selected[0]] if selected else 0.0,
            scores=scores,
            top_k=top,
        )


class _RuleMockActionSelector:
    """Deterministic fallback Stage 3 action selector for offline Cascade smoke testing."""

    name = "mock-action-selector"
    model = "rule-fallback"
    context_mode = "compressed"

    def predict(self, context: str, questions: Any, *, entity_domain: str = "") -> ActionPrediction:
        import re

        del entity_domain
        q_line = next((ln[2:].strip() for ln in context.splitlines() if ln.startswith("Q:")), context)
        low = q_line.lower()
        is_status = bool(re.search(r"(^\s*(is|are|what|how|check)\b|\?)", low))
        resp = SystemOneResponse()
        if not is_status and "include_power" in questions:
            resp["include_power"] = NoulAnswer(noul=True)
            val = "off" if re.search(r"\b(off|shut down|turn off)\b", low) else "on"
            resp["power"] = ChoiceAnswer(choices=[Choice(name=val, confidence=0.95)])
        return ActionPrediction(
            response=resp,
            is_status_query=is_status,
            status_query_confidence=0.92 if is_status else 0.08,
        )

    def predict_batch(self, items: Any) -> list[ActionPrediction]:
        return [self.predict(ctx, qs, entity_domain=dom) for ctx, qs, dom in items]


@dataclass
class DemoTurnResult:
    """Structured trace, timings, reply, and simulated state diff from one demo turn."""

    command: str
    trigger_action: str
    trigger_confidence: float
    trigger_ms: float
    steps: list[dict[str, Any]]
    reply: str
    total_ms: float
    state_diff: dict[str, dict[str, Any]]
    using_mock_models: bool
    harness_mode: str = "agentic"


class DemoSession:
    """Stateful offline smart-home session running `AgenticHarness` or `CascadeHarness` against `SimulatedHATools`."""

    def __init__(
        self,
        *,
        catalog_path: Path = DEMO_CATALOG_PATH,
        seed: int = 42,
        mode: str = "agentic",
        auto_download: bool = False,
        allow_mock: bool = True,
    ) -> None:
        norm_mode = (mode or "agentic").strip().lower()
        if norm_mode not in ("agentic", "cascade"):
            raise ValueError(f"Unsupported demo mode {mode!r}; expected 'agentic' or 'cascade'")
        self.mode: str = norm_mode
        self.auto_download = auto_download
        self.allow_mock = allow_mock
        self.catalog: HouseCatalog = load_house_catalog(catalog_path)
        self.seed = seed
        self._rng = random.Random(seed)
        self.using_mock_models = False

        # Resolve local or Hugging Face ONNX bundles per mode, falling back to rule stubs only when allowed.
        self.trigger_model: Any = None
        self.planner_model: Any = None
        self.param_model: Any = None
        self.readout_model: Any = None
        self.entity_model: Any = None
        self.action_model: Any = None

        self._load_models_for_mode(self.mode)
        self.llm = DemoAnswerer()
        self.reset(seed=seed)

    @property
    def stepper_model(self) -> Any:
        return self.planner_model

    @property
    def set_state_model(self) -> Any:
        return self.param_model

    @property
    def speak_state_model(self) -> Any:
        return self.readout_model

    def _required_keys_for_mode(self, mode: str) -> tuple[str, ...]:
        if mode == "cascade":
            return ("trigger", "entity", "action", "speak_state")
        return ("trigger", "stepper", "set_state", "speak_state")

    def _load_models_for_mode(self, mode: str) -> None:
        """Load ONNX models (or offline rule mocks when allowed) for `agentic` or `cascade` mode."""
        keys = self._required_keys_for_mode(mode)
        local_dirs = {k: resolve_local_model_dir(k) for k in keys}
        loaded = False
        if all(local_dirs.values()):
            dirs = {k: v for k, v in local_dirs.items() if v is not None}
            try:
                self._load_onnx_models(mode, dirs)
                loaded = True
            except ImportError:
                if not self.allow_mock:
                    raise
        elif self.auto_download:
            dirs = ensure_models(keys, auto_download=True)
            self._load_onnx_models(mode, dirs)
            loaded = True

        if not loaded:
            if self.allow_mock:
                self.using_mock_models = True
                self.trigger_model = _RuleMockTrigger()
                self.readout_model = _RuleMockReadoutSelector()
                if mode == "cascade":
                    self.entity_model = _RuleMockEntitySelector()
                    self.action_model = _RuleMockActionSelector()
                else:
                    self.planner_model = _RuleMockStepPlanner()
                    self.param_model = _RuleMockParamSelector()
            else:
                raise FileNotFoundError(
                    f"Exported ONNX models for {mode!r} mode not found locally. Train/export or pass --download."
                )

    def _load_onnx_models(self, mode: str, dirs: dict[str, Path]) -> None:
        self.trigger_model = TriggerGateModel(dirs["trigger"])
        self.readout_model = ReadoutSelectorModel(dirs["speak_state"])
        if mode == "cascade":
            self.entity_model = EntitySelectorModel(dirs["entity"])
            self.action_model = ActionSelectorModel(dirs["action"])
        else:
            self.planner_model = StepPlannerModel(dirs["stepper"])
            self.param_model = ParamSelectorModel(dirs["set_state"])
        self.using_mock_models = False

    def set_mode(self, mode: str) -> None:
        """Switch active harness between `agentic` and `cascade` while preserving current home state."""
        norm_mode = (mode or "").strip().lower()
        if norm_mode not in ("agentic", "cascade"):
            raise ValueError(f"Unsupported demo mode {mode!r}; expected 'agentic' or 'cascade'")
        if norm_mode == self.mode:
            return
        self.mode = norm_mode
        self._load_models_for_mode(norm_mode)
        self._build_harness()

    def _build_harness(self) -> None:
        """Instantiate the active `AgenticHarness` or `CascadeHarness` on current simulated entities."""
        if self.mode == "cascade":
            self.harness: Any = CascadeHarness.from_components(
                entities=self.entities,
                llm=self.llm,
                trigger_model=self.trigger_model,
                entity_model=self.entity_model,
                action_model=self.action_model,
                readout_model=self.readout_model,
                area_names=self.catalog.area_names,
            )
        else:
            self.harness = AgenticHarness.from_components(
                entities=self.entities,
                llm=self.llm,
                trigger_model=self.trigger_model,
                planner_model=self.planner_model,
                param_model=self.param_model,
                readout_model=self.readout_model,
                area_names=self.catalog.area_names,
            )

    def reset(self, *, seed: int | None = None) -> None:
        """Reset simulated home states and rebuild entities."""
        if seed is not None:
            self._rng = random.Random(seed)
        home = sample_house_episode_state(self.catalog, self._rng)
        self.sim = SimulatedHATools(home.initial_states, home.forecasts)
        self.entities: Entities = self.catalog.build_entities(self.sim, include_timer=True)
        self.entity_texts = format_agentic_entity_texts(self.entities, self.catalog.area_names)
        self._build_harness()

    def snapshot_rooms(self) -> list[dict[str, Any]]:
        """Return UI-friendly room cards and current simulated device states."""
        by_area: dict[str, list[dict[str, Any]]] = {a.area_id: [] for a in self.catalog.areas}
        by_area["_global"] = []
        for spec in self.catalog.entities:
            st = self.sim.states.get(spec.entity_id) or {}
            attrs = st.get("attributes") or {}
            entry = {
                "entity_id": spec.entity_id,
                "friendly_name": spec.friendly_name,
                "domain": spec.domain,
                "state": st.get("state", "unknown"),
                "brightness_pct": round(attrs["brightness"] / 2.55) if attrs.get("brightness") is not None else None,
                "color_temp_kelvin": attrs.get("color_temp_kelvin"),
                "rgb_color": attrs.get("rgb_color"),
                "volume_pct": round(attrs["volume_level"] * 100) if attrs.get("volume_level") is not None else None,
                "app_name": attrs.get("app_name"),
                "media_title": attrs.get("media_title"),
                "media_search_query": attrs.get("media_search_query"),
                "source": attrs.get("source"),
                "humidity": attrs.get("humidity"),
                "temperature": attrs.get("temperature"),
                "mode": attrs.get("mode"),
                "cleaning_areas": list(attrs.get("cleaning_areas") or []),
                "is_group": bool(spec.members),
            }
            bucket = spec.area_id if spec.area_id in by_area else "_global"
            by_area[bucket].append(entry)

        rooms = [
            {"area_id": a.area_id, "name": a.name, "devices": by_area[a.area_id]}
            for a in self.catalog.areas
        ]
        if by_area["_global"]:
            rooms.append({"area_id": "_global", "name": "Whole Home & Weather", "devices": by_area["_global"]})
        return rooms

    def snapshot_timers(self) -> list[dict[str, Any]]:
        """Return active in-memory voice timers with remaining seconds for the simulator HUD."""
        timer_ent = self.entities["harness.timer"] if "harness.timer" in self.entities else None
        timers_mgr = getattr(timer_ent, "_timers", None)
        if timers_mgr is None:
            return []
        now = timers_mgr.now()
        out: list[dict[str, Any]] = []
        for t in timers_mgr.pending():
            rem = max(0, int(round((t.due - now).total_seconds())))
            out.append({"id": t.id, "remaining_sec": rem, "due_label": t.due.strftime("%H:%M:%S")})
        return out

    async def toggle_entity(self, entity_id: str) -> dict[str, Any]:
        """Manually toggle a simulated device from the interactive floorplan UI."""
        st = self.sim.states.get(entity_id)
        if st is None:
            raise KeyError(f"Unknown entity: {entity_id}")
        domain = entity_id.split(".", 1)[0]
        cur = str(st.get("state", "off")).lower()

        if domain == "light":
            service = "turn_off" if cur == "on" else "turn_on"
            data = {"brightness_pct": 80} if service == "turn_on" else None
            await self.sim.call("light", service, entity_id, data)
        elif domain == "switch":
            await self.sim.call("switch", "turn_off" if cur == "on" else "turn_on", entity_id)
        elif domain == "humidifier":
            await self.sim.call("humidifier", "turn_off" if cur == "on" else "turn_on", entity_id)
        elif domain == "media_player":
            # Cycle off -> playing -> paused -> off so users can test conditional commands easily.
            if cur in ("off", "standby", "unavailable", "unknown"):
                await self.sim.call("media_player", "turn_on", entity_id)
                await self.sim.call("media_player", "media_play", entity_id)
            elif cur == "playing":
                await self.sim.call("media_player", "media_pause", entity_id)
            else:
                await self.sim.call("media_player", "turn_off", entity_id)
        elif domain == "vacuum":
            if cur == "cleaning":
                await self.sim.call("vacuum", "stop", entity_id)
                self.sim.states[entity_id]["state"] = "docked"
                self.sim.states[entity_id].setdefault("attributes", {})["cleaning_areas"] = []
            else:
                await self.sim.call("vacuum", "start", entity_id)
        elif domain == "scene":
            await self.sim.call("scene", "turn_on", entity_id)
        else:
            raise ValueError(f"Entity {entity_id!r} cannot be toggled manually")

        return self.sim.states[entity_id]

    async def run_command(self, command: str) -> DemoTurnResult:
        """Run one text command through TriggerGate -> AgenticHarness against `SimulatedHATools`."""
        text = (command or "").strip()
        before = self.sim.snapshot_states()
        t_start = time.perf_counter()

        # 1. Stage 1 Trigger Gate
        t0 = time.perf_counter()
        trig = await asyncio.to_thread(self.trigger_model.predict, text, turn_end=True)
        trigger_ms = (time.perf_counter() - t0) * 1000.0

        steps_out: list[dict[str, Any]] = []
        reply = ""
        if trig.action == "accidental":
            reply = ""
            steps_out.append({"op": "accidental_drop", "entity_id": None, "trace": "Dropped accidental wake."})
        elif trig.action == "conversation":
            conv_res = await self.harness._executor.answer_conversation(text)
            reply = conv_res.speech
            steps_out = [{"op": "answer", "entity_id": None, "trace": "Conversational LLM delegation", "ok": not conv_res.hard_error}]
        else:
            if self.mode == "cascade":
                loop_res = await self.harness.run_cascade(text)
            else:
                loop_res = await self.harness.run_agent_loop(text)
            reply = loop_res.result.speech
            steps_out = [{"op": s.op, "entity_id": s.entity_id, "trace": s.trace_line, "ok": s.ok} for s in loop_res.steps]

        total_ms = (time.perf_counter() - t_start) * 1000.0
        after = self.sim.snapshot_states()

        # Compute changed entity states for visual diffing.
        diff: dict[str, dict[str, Any]] = {}
        for eid, st_after in after.items():
            st_before = before.get(eid)
            if st_after != st_before:
                diff[eid] = {"before": st_before, "after": st_after}

        return DemoTurnResult(
            command=text,
            trigger_action=trig.action,
            trigger_confidence=round(float(trig.confidence), 4),
            trigger_ms=round(trigger_ms, 2),
            steps=steps_out,
            reply=reply,
            total_ms=round(total_ms, 2),
            state_diff=diff,
            using_mock_models=self.using_mock_models,
            harness_mode=self.mode,
        )


def _print_turn(res: DemoTurnResult) -> None:
    mode_tag = f" [{res.harness_mode} · {'mock-fallback' if res.using_mock_models else 'ONNX local'}]"
    print(f"\n> {res.command}{mode_tag}")
    print(f"  [trigger] {res.trigger_action} ({res.trigger_confidence:.0%})  {res.trigger_ms:.1f} ms")
    for idx, step in enumerate(res.steps, 1):
        target = f" -> {step['entity_id']}" if step.get("entity_id") else ""
        detail = f" | {step['trace']}" if step.get("trace") else ""
        print(f"  [step {idx}]  {step['op']}{target}{detail}")
    if res.state_diff:
        print(f"  [state]   {len(res.state_diff)} entity state(s) updated: {', '.join(sorted(res.state_diff))}")
    if res.reply:
        print(f"  [reply]   {res.reply}")
    else:
        print("  [reply]   (silent — smart-home action completed)")
    print(f"  [total]   {res.total_ms:.1f} ms")


async def _run_repl(session: DemoSession) -> None:
    print("nano-voice-agent interactive simulator (type /presets, /state, /reset, or /quit)")
    while True:
        try:
            raw = await asyncio.to_thread(input, "\nnva> ")
        except (EOFError, KeyboardInterrupt):
            break
        cmd = raw.strip()
        if not cmd:
            continue
        if cmd in ("/quit", "/exit", "quit", "exit"):
            break
        if cmd == "/reset":
            session.reset()
            print("Simulated home state reset.")
            continue
        if cmd == "/presets":
            for label, utterance in SHOWCASE_PRESETS:
                print(f"\n--- Preset: {label} ---")
                _print_turn(await session.run_command(utterance))
            continue
        if cmd == "/state":
            for room in session.snapshot_rooms():
                active = [f"{d['friendly_name']}={d['state']}" for d in room["devices"] if not d["is_group"]]
                print(f"  {room['name']}: {', '.join(active[:5])}")
            continue
        _print_turn(await session.run_command(cmd))


def _demo_wav_or_mic(wav_path: Path | None, use_mic: bool, transcript_override: str | None) -> str | None:
    """Validate audio capture via `WavFileSource` or `SoundDeviceMicSource` and return command text."""
    if wav_path is None and not use_mic:
        return transcript_override

    from nano_voice_agent.speech.audio_io import SoundDeviceMicSource, WavFileSource

    if wav_path is not None:
        if not wav_path.is_file():
            raise FileNotFoundError(f"WAV file not found: {wav_path}")
        src = WavFileSource(wav_path, realtime=False)

        async def _drain() -> int:
            n = 0
            async for chunk in src.frames():
                n += len(chunk)
            return n

        total_bytes = asyncio.run(_drain())
        dur_s = total_bytes / (16000 * 2)
        print(f"[audio] Loaded {wav_path.name} via WavFileSource ({dur_s:.2f}s, 16 kHz mono PCM16)", flush=True)
        if transcript_override:
            return transcript_override
        print("[audio] Pass --once '<transcript>' alongside --wav or start the Nemotron STT server for live ASR.", flush=True)
        return None

    if use_mic:
        src = SoundDeviceMicSource()
        print("[audio] Recording 3.0s from default microphone via SoundDeviceMicSource...", flush=True)

        async def _capture() -> int:
            n = 0
            target = 16000 * 2 * 3
            async for chunk in src.frames():
                n += len(chunk)
                if n >= target:
                    src.stop()
                    break
            return n

        try:
            captured = asyncio.run(_capture())
        except Exception as exc:
            print(f"[audio] Microphone capture requires the `[mic]` extra (sounddevice): {exc}", flush=True)
            return transcript_override
        print(f"[audio] Captured {captured / (16000 * 2):.2f}s (16 kHz mono PCM16).", flush=True)
        if transcript_override:
            return transcript_override
        print("[audio] Start the Nemotron STT server or pass --once '<transcript>' to evaluate the captured audio.", flush=True)
        return None
    return transcript_override


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nano-voice-agent", description="Local sub-100ms agentic smart-home voice stack")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run the zero-hardware interactive CLI simulator")
    p_demo.add_argument("--mode", choices=("agentic", "cascade"), default="agentic", help="Harness architecture")
    p_demo.add_argument("--catalog", type=Path, default=DEMO_CATALOG_PATH)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--download", action="store_true", help="Auto-download ONNX weights from Hugging Face Hub")
    p_demo.add_argument("--presets", action="store_true", help="Run all showcase presets non-interactively and exit")
    p_demo.add_argument("--once", default=None, help="Run a single command and exit")
    p_demo.add_argument("--wav", type=Path, default=None, help="Inspect/replay a 16kHz WAV file via WavFileSource")
    p_demo.add_argument("--mic", action="store_true", help="Capture a 3s sample from laptop mic via SoundDeviceMicSource")
    p_demo.add_argument("--json", action="store_true", help="Emit JSON turn output for --once or --presets")

    p_web = sub.add_parser("web", help="Launch the interactive web simulator (local & Hugging Face Space)")
    p_web.add_argument("--mode", choices=("agentic", "cascade"), default="agentic", help="Initial harness mode")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=7860)
    p_web.add_argument("--catalog", type=Path, default=DEMO_CATALOG_PATH)
    p_web.add_argument("--download", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "web":
        from nano_voice_agent.demo.web import serve_web_demo

        serve_web_demo(host=args.host, port=args.port, catalog_path=args.catalog, mode=args.mode, auto_download=args.download)
        return 0

    session = DemoSession(catalog_path=args.catalog, seed=args.seed, mode=args.mode, auto_download=args.download)
    effective_once = _demo_wav_or_mic(args.wav, args.mic, args.once)
    if effective_once:
        res = asyncio.run(session.run_command(effective_once))
        if args.json:
            import json
            from dataclasses import asdict

            print(json.dumps(asdict(res), indent=2))
        else:
            _print_turn(res)
        return 0
    if args.wav is not None or args.mic:
        return 0
    if args.presets:
        async def _all() -> list[DemoTurnResult]:
            out: list[DemoTurnResult] = []
            for label, utt in SHOWCASE_PRESETS:
                session.reset()
                turn = await session.run_command(utt)
                out.append(turn)
                if not args.json:
                    print(f"\n--- Preset: {label} ---")
                    _print_turn(turn)
            return out

        results = asyncio.run(_all())
        if args.json:
            import json
            from dataclasses import asdict

            print(json.dumps([asdict(r) for r in results], indent=2))
        return 0
    asyncio.run(_run_repl(session))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
