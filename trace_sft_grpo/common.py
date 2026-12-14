"""One prompt and answer parser shared by Project 2 evaluation and training."""
import csv
from pathlib import Path
from starter.reward import messages, parse_answer as official_parse, INVALID

ROOT = Path(__file__).resolve().parent
MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
MAX_NEW_TOKENS = 64
INVALID_ANSWER = INVALID


def read_rows(path):
    with Path(path).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Empty file or duplicate IDs: {path}')
    return rows


def parse_answer(text):
    """Use the supplied parser, representing its invalid sentinel as None internally."""
    answer = official_parse(text)
    return None if answer == INVALID else answer
