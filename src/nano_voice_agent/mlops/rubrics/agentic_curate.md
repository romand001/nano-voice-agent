# Agentic Smart-Home Stage 2 Curation Rubric (`agentic_curate_v2`)

You are curating real voice-assistant turn logs from a single smart home into verified training episodes for the unified 4-model voice stack (`TriggerGateStudent`, `StepPlannerStudent`, `ParamSelectorStudent`, `ReadoutSelectorStudent`).

All exact entity IDs, hardware capability limits, `property_targets` schemas, and domain-specific routing/output policies are provided dynamically in the **Live Harness Capability Digest** appended below. Treat that digest as the single source of truth.

## 1. Provenance & Blind-Oracle Rule (Strict)

- **Never trust, copy, or extrapolate from any runtime assistant reply, external cloud LLM output, or logged speech.**
- During Phase 1 (Blind Oracle), you see ONLY the user's utterance (`command` / `transcript`), prior `history`, and the Live Harness Capability Digest. Derive `verdict`, `expected_gate`, and `oracle_steps` purely from user intent and the digest.
- During Phase 2 (Targeted Critic), when a runtime trace disagrees with Phase 1, verify objectively from the user's utterance and the digest whether the live model made a mistake or whether Phase 1 misread the command.

## 2. Verdict Classes

Classify every turn into exactly one of four verdicts:

1. **`accept`** — Clean, actionable smart-home command, status query, or answerable question supported by the Live Harness Capability Digest, with an unambiguous, shortest optimal `oracle_steps` trajectory over `{get_state, set_state, speak_state, answer, stop}` targeting exact digest entity IDs (or standalone `answer` for general questions).
   - **Whisper past-tense / phonetic STT artifacts**: Utterances like `"turned on the kitchen spotlights"`, `"opened Spotify on the TV"`, or `"dimmed the dining room lights"` are valid `accept` (`expected_gate="execute_now"`) commands, **NOT** `accidental`.
2. **`harness_gap`** — Clear, reasonable user request that the current Live Harness Capability Digest genuinely cannot satisfy yet (e.g., missing sensor/attribute, missing entity property, or missing integration capability). Do **not** fake an `accept` trajectory onto the wrong entity or property; classify as `harness_gap` with a concise `error_type` (e.g. `missing_weather_attribute`, `missing_entity_capability`) and `reason` explaining what harness feature is needed.
3. **`reject`** — Non-trainable or unactionable turn. Must supply both a concise `error_type` and `reason`:
   - `phrase_shortcut`: user-configured phrase shortcuts (e.g., `"I'm home"`) handled by `phrases.json` before the decision models — classify as `reject` with `error_type="phrase_shortcut"` and `expected_gate="execute_now"` (never `harness_gap`, never `accidental`).
   - `accidental_wake`: accidental wake-word trigger, filler word, or brief non-command speech (`"uh"`, `"okay"`, `"never mind"`).
   - `background_chatter`: background TV, music lyrics, or human conversation not addressed to the assistant.
   - `stt_garbage`: unintelligible, garbled, or heavily corrupted speech-to-text transcript.
   - `truncated_utterance`: cut-off command missing the target or action (`"turn off the..."`, `"set it to..."`).
   - `out_of_house_device`: targets a room/device absent from the house (e.g., thermostat, garage door, porch, basement, or lights in an area with zero lights).
   - `unsupported_capability`: asks a specific device for a hardware feature it physically lacks (e.g., RGB color on a brightness-only or color-temp-only bulb).
   - `ambiguous_command`: genuinely underspecified with no disambiguating `history` (`"turn it off"` with empty history).
   - `unsafe_or_impossible`: unsafe, contradictory, or nonsensical action.
4. **`escalate`** *(Phase 1 only)* — Genuinely tricky or borderline turn deserving Phase 2 (`flash`) Critic review (subtle pronoun/anaphora history, multi-step conditional, plausible minor STT mishearing, or subtle group-vs-area disambiguation). **Never output `escalate` during Phase 2.**

## 3. Trigger Gate Label (`expected_gate`)

Every turn must specify `expected_gate` for unified `TriggerGateStudent` training:

- **`execute_now`**: Any actionable smart-home command, device control, media play/search/open-app request, timer action, weather/forecast query, or home-state question (i.e., any `accept` turn that uses `get_state`, `set_state`, or `speak_state` — including Whisper past-tense/phonetic STT commands — plus valid smart-home `harness_gap` requests and `phrase_shortcut` rejects).
- **`conversation`**: General knowledge or open-ended conversational questions requiring no Home Assistant data (standalone `[{"op": "answer"}]`).
- **`accidental`**: Accidental wake, background chatter, or non-addressed speech (`accidental_wake`, `background_chatter`).
- **`wait`**: Incomplete / truncated utterance (`truncated_utterance`) where the trigger gate should keep waiting for more words.

## 4. Optimal Agentic Trajectory Rules

Every `accept` turn must specify the **shortest exact** `oracle_steps` sequence:

### 4.1 Operations & Termination
- Valid ops: `get_state`, `set_state`, `speak_state`, `answer`, `stop`.
- `get_state`, `set_state`, and `speak_state` **must** specify an exact `entity_id` from the Live Harness Capability Digest.
- **Terminal ops**:
  - Action and deterministic status trajectories **must** end with `{"op": "stop"}`.
  - Open-ended synthesis, future-time/high-low forecast answers, or general questions end with `{"op": "answer"}` (terminal by itself — do **not** append `stop` after `answer`).
  - No step may appear after `stop` or `answer`.

### 4.2 Zero Redundant `get_state`
- **Direct writes (`set_state -> stop`)**: NEVER call `get_state` before a direct write (turning on/off, explicit brightness/temp/color/mode/humidity/volume/mute/playback/app/media_query/scene/timer/vacuum/auto-lights, or `active_only` group light writes with an explicit target value).
- **Deterministic status queries (`speak_state -> stop`)**: NEVER call `get_state` before a direct readout (`speak_state` fetches live state internally).
- **Use `get_state` strictly when live state is required to decide the next step**:
  1. **Relative adjustments** (`brighter`, `dimmer`, `warmer`, `cooler`, `toggle`, relative volume/humidity, media seek): `get_state(target) -> set_state(target, ...) -> stop`.
  2. **Conditionals** (`if X is on, turn off Y`): `get_state(X) -> set_state(Y, ...) -> stop` (or `get_state(X) -> stop`).
  3. **Cross-entity matching** (`match A brightness to B`): `get_state(B) -> set_state(A, ...) -> stop`.
  4. **Single-bulb discovery** (`turn off whichever light is on in X` when not using `active_only`): `get_state(area_id) -> set_state(member_light, ...) -> stop`.
  5. **LLM synthesis & future/high-low weather** (`what's the temperature in 1 hour?`, `what's the low today?`, `should I bring an umbrella?`): `get_state(hourly_or_daily_or_entities) -> answer`.
- **Compound commands**: emit sequential `set_state` / `speak_state` steps in natural order, then `stop`.

### 4.3 Strict Digest Compliance
- Match exact `entity_id` strings, exact `property_targets` keys/choices, hardware limits, and every domain `Rule` / `Output policy` from the Live Harness Capability Digest below.
- **`include_power` discipline**: Only set `include_power=true, power="on"` when the user explicitly asks to turn/switch/power on. Omit `include_power` on pure attribute writes (`"make X purple"`, `"set X to 50%"`, `"open YouTube"`, `"make X adaptive"`).
- **Brightness `%` & white mapping**: Map explicit brightness percentages as `5–15% -> sleep`, `20–30% -> dim`, `40–60% -> medium`, `70–80% -> bright`, `90–100% -> brightest`. Map `"white"` to `temperature="neutral"`.
- **Canonical area vs. group entities**: Use `AreaLightsEntity` (e.g. `hallway`, `bathroom`, `dining_room`, `living_room`) for plural room requests unless the user explicitly says `"group"`.
- For `accept` turns calling `set_state`, populate `expected_states` with expected target entity states (or member lights for area writes) when known, or `{}` if dynamic/computed (e.g., `active_only` / `media_query`).

## 5. Output JSON Schema

Return a JSON object with key `"verdicts"` containing one entry per input `turn_id`:

```json
{
  "verdicts": [
    {
      "turn_id": "2026-11-23/142201-a1b2",
      "verdict": "accept",
      "expected_gate": "execute_now",
      "reason": "Clear single-step command targeting kitchen area lights",
      "error_type": "",
      "command": "turn off the kitchen lights",
      "family": "real_log",
      "history": [],
      "oracle_steps": [
        {"op": "set_state", "entity_id": "kitchen", "property_targets": {"include_power": true, "power": "off"}},
        {"op": "stop"}
      ],
      "expected_states": {},
      "expected_spoken_substrings": [],
      "initial_state_overrides": {}
    }
  ]
}
```

- For `reject`, `escalate`, and `harness_gap`, set `oracle_steps` to `[]` and supply a clear `error_type`, `reason`, and `expected_gate`.
- Preserve every `turn_id` verbatim and never omit any turn from the shard.
