"""Timer button label of the Hermes screen (`minutesText` in screen/app.js), run in Node if installed."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
COPIES = (
    "custom_components/hermes_voice/screen/app.js",
    "skill/hermes-voice-setup/assets/hermes_voice/screen/app.js",
)
LABELS = [
    (45, "45 s"),
    (90, "2 min"),
    (3569, "59 min"),
    (3570, "1 h"),  # 59.5 minutes rounds up to the hour, not to "60 min"
    (3600, "1 h"),
    (5400, "1 h 30 min"),
    (7140, "1 h 59 min"),
    (7199, "2 h"),  # "Wait 7199 seconds" used to read "1 h 60 min"
    (7200, "2 h"),
]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("copy", COPIES)
def test_minutes_text(copy: str) -> None:
    source = (ROOT / copy).read_text(encoding="utf-8")
    match = re.search(r"^  function minutesText\(sec\) \{\n.*?^  \}\n", source, re.DOTALL | re.MULTILINE)
    assert match, "minutesText not found"
    seconds = [sec for sec, _ in LABELS]
    script = f"{match.group(0)}\nconsole.log(JSON.stringify({seconds}.map(minutesText)));"
    out = subprocess.run(["node"], input=script, capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [label for _, label in LABELS]
