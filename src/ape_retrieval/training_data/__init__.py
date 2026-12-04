"""Frozen development split and question-blind proposition generation."""

import json
from pathlib import Path

SETTINGS_PATH = Path('configs/training-data.json')
SETTINGS = json.loads(SETTINGS_PATH.read_text())
