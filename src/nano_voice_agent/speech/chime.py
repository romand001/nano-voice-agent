"""The tune a timer plays when it elapses: about 3 s of wire PCM, made once. No I/O."""

from __future__ import annotations

import math
from array import array
from functools import cache

from nano_voice_agent.speech.audio import WIRE_FORMAT

# a soft marimba: each note strikes and fades, which is less jarring than a tone that stops abruptly.
# A wooden bar's partials (1x, ~3.9x, ~9.2x) with the upper ones dying fastest: (ratio, amplitude, decay per second)
PARTIALS = ((1.0, 1.0, 3.0), (3.93, 0.35, 12.0), (9.2, 0.12, 30.0))
# a rising G4-B4-D5 that lands on G5, (Hz, start in seconds), played twice
MOTIF = ((392.0, 0.0), (493.9, 0.18), (587.3, 0.36), (784.0, 0.62))
REPEAT_SEC = 1.5
NOTE_SEC = 1.6
TOTAL_SEC = 3.2
# below full scale, so the speaker amplifier does not clip
PEAK = 0.45 * 32767
# each note's attack, so it does not click, and the fade at the very end
ATTACK_SEC = 0.005
FADE_SEC = 0.05


@cache
def chime_pcm() -> bytes:
    rate = WIRE_FORMAT.sample_rate
    mix = [0.0] * int(TOTAL_SEC * rate)
    notes = [(hz, start + repeat * REPEAT_SEC) for repeat in range(2) for hz, start in MOTIF]

    # add each note into the mix
    for hz, start in notes:
        first = int(start * rate)
        for i in range(min(int(NOTE_SEC * rate), len(mix) - first)):
            t = i / rate
            strike = sum(amp * math.exp(-decay * t) * math.sin(2 * math.pi * hz * ratio * t) for ratio, amp, decay in PARTIALS)
            mix[first + i] += min(1.0, t / ATTACK_SEC) * strike

    # scale to the peak, and fade the last notes' tail to silence
    loudest = max(abs(sample) for sample in mix)
    fade = FADE_SEC * rate
    return array('h', (
        int(PEAK * sample / loudest * min(1.0, (len(mix) - i) / fade)) for i, sample in enumerate(mix)
    )).tobytes()
