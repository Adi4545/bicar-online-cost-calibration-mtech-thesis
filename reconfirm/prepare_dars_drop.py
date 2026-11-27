"""Build an outcome-blind, passage-disjoint dense replay panel from DARS DROP-800."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import sys
import unicodedata


REVISION = 'd7bdd3638d263986f32ee928a19e0e2868e69bab'
SOURCES = {
    'train': ('dars_drop_train.jsonl', 'e6277308376e877c069af8f6737fed302f096769e262379e5681a430f5f678c4'),
    'test': ('dars_drop_test.jsonl', '8c06cc332a04982e582a26a6a98f646bc7269567ed641ce6b0a14131e4fd2e06'),
    'metadata': ('dars_drop_metadata.json', 'f69cc58c28c2e396bcdeb0b035293f2dec0a9e08e2604b4fa76b0b63bee78827'),
}
MODELS = (
    'deepseek/deepseek-chat-v3.1', 'google/gemini-2.5-flash-lite',
    'google/gemma-3-12b-it', 'meta-llama/llama-3.3-70b-instruct',
    'mistralai/mistral-small-3.2-24b-instruct', 'qwen/qwen3-32b',
)


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def digest_text(text):
    return sha256(text.encode('utf-8')).hexdigest()


def digest_file(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def original_key(context, question):
    return digest_text(json.dumps([normalize(context), normalize(question)], ensure_ascii=False))


def selected(record, split):
    if split == 'train':
        return record['prompt_variant_id'] == 0 and record['decode_id'] == 0
    return (
        record['observation_type'] == 'decoding_variation'
        and record['prompt_variant_id'] == -1
        and record['decoding_strategy_id'] == 'low_temp'
    )


def read_split(path, split):
    expected_temperature = {'train': 0.7, 'test': 0.2}[split]
    groups = defaultdict(dict)
    counts = Counter()
    response_ids = set()
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            counts['archived_records'] += 1
            if not selected(record, split):
                continue
            qid, model = record['query_id'], record['model']
            if model not in MODELS or model in groups[qid]:
                raise ValueError(f'Unexpected or repeated model on {qid}: {model}')
            if record['split'] != split or record['dataset'] != 'drop-800':
                raise ValueError(f'Record split or dataset differs on {qid}')
            expected_config = {'temperature': expected_temperature, 'top_p': 0.95, 'max_tokens': 512}
            if record['request_config'] != expected_config:
                raise ValueError(f'Record request config differs on {qid}')
            if split == 'test' and record['input_question'] != record['original_question']:
                raise ValueError(f'Test observation is a rewrite on {qid}')
            if split == 'train' and record['prompt_variant_source'] != 'rewrite':
                raise ValueError(f'Train observation is not the declared rewrite on {qid}')
            usage = record['usage']
            cost, score = record['cost'], record['score']
            if not math.isfinite(cost) or cost <= 0 or usage['cost'] != cost:
                raise ValueError(f'Invalid reported usage cost on {qid}, {model}')
            if not all(isinstance(usage[k], int) and usage[k] > 0 for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')):
                raise ValueError(f'Invalid provider usage on {qid}, {model}')
            if record['score_type'] != 'continuous_drop_f1' or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f'Invalid DROP F1 on {qid}, {model}')
            response_id = record['openrouter_response_id']
            if not response_id or response_id in response_ids:
                raise ValueError(f'Missing or repeated OpenRouter response ID on {qid}, {model}')
            response_ids.add(response_id)
            counts['selected_cells'] += 1
            groups[qid][model] = record

    rows = []
    for qid, records in sorted(groups.items()):
        if set(records) != set(MODELS):
            raise ValueError(f'Missing model record on {qid}')
        texts = {(row['context'], row['input_question'], row['original_question']) for row in records.values()}
        if len(texts) != 1:
            raise ValueError(f'Models received different passage or question on {qid}')
        context, question, original = texts.pop()
        if not all(value.strip() for value in (context, question, original)):
            raise ValueError(f'Missing input text on {qid}')
        # Use the question wording of the scored request and its shared passage.
        prompt = f'Passage: {context}\nQuestion: {question}'
        flat = {
            'prompt': prompt,
            'prompt_hash': digest_text(normalize(prompt)),
            'canonical_prompt_hash': original_key(context, original),
            'canonical_group': digest_text(normalize(context)),
            'source_split': split,
            'prompt_id': qid,
        }
        for model in MODELS:
            flat[f'score__{model}'] = records[model]['score']
            flat[f'cost__{model}'] = records[model]['cost']
        rows.append(flat)
    counts['released_prompt_ids'] = len(rows)
    counts['released_passage_groups'] = len({r['canonical_group'] for r in rows})
    return rows, dict(counts), response_ids


def prepare(source, output):
    dependencies = Path(__file__).with_name('parquet_dependencies')
    if dependencies.is_dir():
        sys.path.insert(0, str(dependencies))
    import pyarrow as pa
    import pyarrow.parquet as pq

    for name, (filename, wanted) in SOURCES.items():
        if digest_file(source / filename) != wanted:
            raise ValueError(f'Pinned {name} input hash differs')
    train, train_counts, train_responses = read_split(source / SOURCES['train'][0], 'train')
    released_test, test_counts, test_responses = read_split(source / SOURCES['test'][0], 'test')
    if (len(train), len(released_test)) != (200, 600):
        raise ValueError('Unexpected released split sizes')
    if train_responses & test_responses or {r['prompt_id'] for r in train} & {r['prompt_id'] for r in released_test}:
        raise ValueError('Response or query identifier crosses the released split')
    train_passages = {r['canonical_group'] for r in train}
    seen_canonical = {r['canonical_prompt_hash'] for r in train}
    if len(seen_canonical) != len(train):
        raise ValueError('Duplicate normalized canonical prompts in training split')
    test = []
    excluded_passages = 0
    excluded_duplicates = 0
    test_overlap_passages = set()
    for row in released_test:
        passage = row['canonical_group']
        canonical = row['canonical_prompt_hash']
        if passage in train_passages:
            test_overlap_passages.add(passage)
            excluded_passages += 1
            continue
        if canonical in seen_canonical:
            excluded_duplicates += 1
            continue
        seen_canonical.add(canonical)
        test.append(row)
    if not test or len({r['prompt_hash'] for r in train + test}) != len(train) + len(test):
        raise ValueError('Empty test set or duplicate normalized observed input')
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'dars_drop_prepared.parquet'
    pq.write_table(pa.Table.from_pylist(train + test), path, compression='zstd')
    audit = {
        'source_revision': REVISION,
        'sources': SOURCES,
        'source_models': MODELS,
        'model_count': len(MODELS),
        'train': train_counts,
        'test': test_counts,
        'train_selection': 'first rewrite (variant 0) and first recorded decode (decode 0), temperature 0.7',
        'test_selection': 'original wording (variant -1), decoding_variation, low_temp (temperature 0.2)',
        'test_train_passage_groups_shared_before_exclusion': len(test_overlap_passages),
        'test_rows_excluded_for_train_passage_overlap': excluded_passages,
        'test_rows_excluded_for_repeated_normalized_original_prompt': excluded_duplicates,
        'prepared_rows': {'train': len(train), 'test': len(test)},
        'prepared_passage_groups': {'train': len(train_passages), 'test': len({r['canonical_group'] for r in test})},
        'prepared_sha256': digest_file(path),
        'score': 'Archived continuous DROP F1, bounded 0 to 1',
        'cost': 'Archived OpenRouter USD usage.cost. No raw token repricing, normalization, or cache discount assumption.',
    }
    (output / 'dars_drop_preparation.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
