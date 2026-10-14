"""Run weighted MiniLM on the exact first 100 ESConv train triples used by the LLM audit.

From project root:
  python -m dataset.check.compare_esconv_minilm_llm \
    --checkpoint dataset/data/models/valence/weighted/best.pt

The optional existing LLM annotations are used only for comparison, never as ground truth.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from dataset.check.check_esconv_llm_valence import load_rows
from dataset.valence.train import MiniLMValence

LABELS = ('negative', 'neutral', 'positive')


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('dialogue_policy/data/processed/esconv_interactions.jsonl'))
    p.add_argument('--checkpoint', type=Path, default=Path('dataset/data/models/valence/weighted/best.pt'))
    p.add_argument('--llm-dir', type=Path, default=Path('dataset/check/logs/esconv_llm_valence'))
    p.add_argument('--output-dir', type=Path, default=Path('dataset/check/logs/esconv_minilm_llm_compare'))
    p.add_argument('--num-samples', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()
    if args.num_samples < 1 or args.batch_size < 1:
        p.error('num-samples and batch-size must be positive')

    # Exactly the same selection function and order as the prior LLM script.
    rows = load_rows(args.input, 'train', args.num_samples, 'first', 42)
    signatures = [{'sample_id': i, 'conv_id': str(r['conv_id']), 'turn_id': str(r['turn_id'])}
                  for i, r in enumerate(rows)]
    selected_path = args.llm_dir / 'selected_samples.json'
    if selected_path.exists():
        expected = json.loads(selected_path.read_text(encoding='utf-8'))
        if expected != signatures:
            raise ValueError('First-N ESConv samples do not match LLM selected_samples.json. '
                             'Check the input JSONL, selection settings, and sample count.')
    else:
        print('NOTE: selected_samples.json not found; selecting first N using the same LLM loader.', flush=True)

    llm_path = args.llm_dir / 'llm_annotations.jsonl'
    llm_by_id = {}
    if llm_path.exists():
        with llm_path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                a = json.loads(line)
                idx = int(a['sample_id'])
                if idx >= len(rows):
                    continue
                row = rows[idx]
                if (str(a['conv_id']), str(a['turn_id'])) != (str(row['conv_id']), str(row['turn_id'])):
                    raise ValueError(f'LLM annotation identity mismatch at sample_id={idx}')
                if a['llm_label'] not in LABELS:
                    raise ValueError(f'Invalid LLM label at sample_id={idx}')
                llm_by_id[idx] = a
    else:
        print('NOTE: llm_annotations.jsonl not found; MiniLM-only log will be generated.', flush=True)

    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model_id = checkpoint.get('model_id', 'sentence-transformers/all-MiniLM-L6-v2')
    model = MiniLMValence(model_id=model_id, unfrozen_layers=int(checkpoint.get('unfrozen_layers', 3)))
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    max_length = int(checkpoint.get('max_length', 128))

    results = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            encoded = tokenizer([r['next_user_utterance'] for r in batch], padding=True,
                                truncation=True, max_length=max_length, return_tensors='pt')
            logits = model(**{k: v.to(device) for k, v in encoded.items()})
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()
            for offset, (row, probs) in enumerate(zip(batch, probabilities)):
                i = start + offset
                predicted = LABELS[max(range(3), key=lambda k: probs[k])]
                llm = llm_by_id.get(i)
                results.append({
                    'sample_id': i, 'conv_id': str(row['conv_id']), 'turn_id': str(row['turn_id']),
                    'current_user': row['user_utterance'], 'agent_response': row['agent_response'],
                    'next_user': row['next_user_utterance'],
                    'minilm_label': predicted,
                    'minilm_probabilities': {k: round(float(v), 6) for k, v in zip(LABELS, probs)},
                    'llm_label': llm['llm_label'] if llm else None,
                    'llm_reason_ko': llm.get('reason_ko') if llm else None,
                    'translations_ko': llm.get('translations_ko') if llm else None,
                    'agree': (predicted == llm['llm_label']) if llm else None,
                })

    counts = Counter(r['minilm_label'] for r in results)
    compared = [r for r in results if r['llm_label'] is not None]
    disagreements = [r for r in compared if not r['agree']]
    matrix = {llm: {mini: 0 for mini in LABELS} for llm in LABELS}
    for r in compared:
        matrix[r['llm_label']][r['minilm_label']] += 1
    summary = {
        'sample_count': len(results), 'minilm_counts': dict(counts),
        'minilm_negative_rate': counts['negative'] / len(results),
        'llm_compared_count': len(compared),
        'llm_counts_on_matched_samples': dict(Counter(r['llm_label'] for r in compared)),
        'agreement_rate': sum(r['agree'] for r in compared) / len(compared) if compared else None,
        'disagreement_count': len(disagreements),
        'confusion_matrix_rows_llm_columns_minilm': matrix,
        'note': 'LLM labels are reference annotations, not human ground truth. No true accuracy is claimed.',
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'summary.json', summary)
    with (args.output_dir / 'all_predictions.jsonl').open('w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    def format_log(items: list[dict], title: str) -> str:
        lines = [title, '=' * 100, f'MiniLM: {dict(counts)}',
                 f'LLM compared: {len(compared)} | Agreements: {len(compared) - len(disagreements)} '
                 f'| Disagreements: {len(disagreements)}', '']
        for r in items:
            lines += [
                '-' * 100,
                f"[{r['sample_id'] + 1:03d}] conv_id={r['conv_id']} turn_id={r['turn_id']}",
                f"MiniLM: {r['minilm_label'].upper()} | LLM: {(r['llm_label'] or 'N/A').upper()} "
                f"| Agree: {r['agree']}",
                f"MiniLM probabilities: {r['minilm_probabilities']}",
                f"CURRENT USER: {r['current_user']}",
                f"AGENT RESPONSE: {r['agent_response']}",
                f"NEXT USER: {r['next_user']}",
            ]
            if r['llm_reason_ko']:
                lines.append(f"LLM reason: {r['llm_reason_ko']}")
            if r['translations_ko']:
                t = r['translations_ko']
                lines += ['[한국어 번역]', f"현재 사용자: {t['current_user']}",
                          f"에이전트 응답: {t['agent_response']}", f"다음 사용자: {t['next_user']}"]
            lines.append('')
        return '\n'.join(lines) + '\n'

    (args.output_dir / 'comparison.log').write_text(format_log(results, 'ESConv MiniLM vs LLM: all samples'), encoding='utf-8')
    (args.output_dir / 'disagreements.log').write_text(format_log(disagreements, 'ESConv MiniLM vs LLM: disagreements'), encoding='utf-8')
    (args.output_dir / 'minilm_negative.log').write_text(format_log([r for r in results if r['minilm_label'] == 'negative'], 'ESConv MiniLM negative predictions'), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'Logs saved to: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
