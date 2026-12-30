"""Prompt stripping, clause splitting, and question formatting helpers."""

from __future__ import annotations

import re

from nano_voice_agent.contract.tokenizer import active_wake_tokens

PROMPT_END = '\nHere is the user '
STEP_BLOCK = re.compile(r'\n\nStep (\d+) targets ')
STEP_QUESTION = re.compile(r'step_(\d+)_')
TARGET_QUESTION = re.compile(r'step_(\d+)_target_entity')

CLAUSE_SPLIT = re.compile(r'\s*(?:[,;]|\.\s|\band then\b|\bthen\b|\band\b|\balso\b)\s*', re.IGNORECASE)
FILLERS = {'please', 'ok', 'okay', 'um', 'uh', 'hmm', 'hey', 'so', 'now', 'well', 'oh', 'thanks', 'thank you'}
MAX_CLAUSES = 5


def variable_part(state: str) -> str:
    """Strip the fixed system prompt and keep only the command and step blocks."""
    _, found, tail = state.partition(PROMPT_END)
    if not found:
        raise ValueError(f'no {PROMPT_END.strip()!r} line in state: did a system prompt change?')
    return tail.split('\n', 1)[1].strip()


def context(question_name: str, state: str, *, command_fallback: bool = False) -> str:
    """Return the command plus this question's own Step n target block."""
    text = variable_part(state)
    command, *blocks = STEP_BLOCK.split(text)
    targets = dict(zip(blocks[::2], blocks[1::2]))
    m = STEP_QUESTION.match(question_name)
    if not m or m[1] not in targets:
        return command.strip() if command_fallback else text
    return f'{command.strip()}\n\nStep {m[1]} targets {targets[m[1]].strip()}'


def clauses(command: str) -> list[str]:
    """Split a command into up to MAX_CLAUSES clauses, dropping configured wake words and fillers."""
    wake = active_wake_tokens()
    out = []
    for piece in CLAUSE_SPLIT.split(command):
        piece = piece.strip().strip('.,;:!?').strip()
        norm = re.sub(r'[^\w\s]', '', piece.lower()).strip()
        if norm and norm not in wake and norm not in FILLERS:
            out.append(piece)
    return out[:MAX_CLAUSES]
