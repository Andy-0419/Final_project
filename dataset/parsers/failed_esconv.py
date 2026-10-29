"""Failed-ESConv adapter: normalize speaker roles and reuse the ESConv parser.

No raw files are changed. A temporary normalized JSON is passed to the existing
ESConv extraction pipeline, preserving the same window and terminal rules.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Iterator

from dataset.parsers.esconv import parse_esconv

_ROLE_MAP = {'speaker': 'seeker', 'listener': 'supporter'}


def parse_failed_esconv(raw_json: str | Path, max_context_turns: int | None = 6) -> Iterator[dict[str, Any]]:
    with Path(raw_json).open(encoding='utf-8') as f:
        conversations = json.load(f)
    if not isinstance(conversations, list):
        raise ValueError('Failed-ESConv raw JSON must be a list of conversations')
    normalized = []
    for idx, conv in enumerate(conversations):
        if not isinstance(conv, dict) or not isinstance(conv.get('dialog'), list):
            raise ValueError(f'Invalid conversation at index {idx}')
        new_conv = dict(conv)
        # Explicit stable ID within this source; avoids collision with ESConv.
        new_conv['conv_id'] = f'failed_esconv_{idx}'
        new_dialog = []
        for turn in conv['dialog']:
            role = turn.get('speaker')
            if role not in _ROLE_MAP:
                raise ValueError(f'Unexpected Failed-ESConv role: {role!r}')
            new_dialog.append({**turn, 'speaker': _ROLE_MAP[role]})
        new_conv['dialog'] = new_dialog
        normalized.append(new_conv)
    # Existing parser takes a path, so reuse it without altering its API.
    with tempfile.TemporaryDirectory(prefix='failed_esconv_') as tmp:
        normalized_path = Path(tmp) / 'normalized.json'
        normalized_path.write_text(json.dumps(normalized, ensure_ascii=False), encoding='utf-8')
        for item in parse_esconv(normalized_path, max_context_turns=max_context_turns):
            item['dataset'] = 'failed_esconv'
            item['source_dataset'] = 'failed_esconv'
            item['metadata'] = {**item['metadata'], 'source_dataset': 'failed_esconv', 'failed_conversation': True}
            yield item
