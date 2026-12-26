"""Parser for multi-speaker dialogue scripts.

Supported line formats:
  Speaker [optional style]: Spoken text here
  Speaker: Spoken text here
  Continuation line appended to previous turn
  # Comment line (ignored)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TURN_RE = re.compile(
    r"^\s*([A-Za-z0-9_\u0900-\u097F][A-Za-z0-9_.\s\-\u0900-\u097F]{0,40}?)"
    r"(?:\s*\[([^\]]+)\])?\s*:\s*(.+?)\s*$"
)


@dataclass
class DialogueTurn:
    speaker: str
    text: str
    style: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"speaker": self.speaker, "text": self.text, "style": self.style}


def parse_dialogue_script(script: str) -> list[DialogueTurn]:
    """Parse a multi-speaker dialogue script into structured turns."""
    turns: list[DialogueTurn] = []

    for raw_line in script.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        match = _TURN_RE.match(line)
        if match:
            speaker = match.group(1).strip()
            style = (match.group(2) or "").strip()
            text = match.group(3).strip()
            if text:
                turns.append(DialogueTurn(speaker=speaker, text=text, style=style))
        elif turns:
            turns[-1].text = f"{turns[-1].text} {line}".strip()
        else:
            turns.append(DialogueTurn(speaker="Narrator", text=line, style=""))

    return turns


def unique_speakers(turns: list[DialogueTurn]) -> list[str]:
    """Return speakers in order of first appearance."""
    seen: list[str] = []
    for turn in turns:
        if turn.speaker not in seen:
            seen.append(turn.speaker)
    return seen
