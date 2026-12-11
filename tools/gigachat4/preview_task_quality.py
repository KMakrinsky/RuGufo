"""Natural-EOS task completion over the same frozen Russian 8K fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from preview_research import CAPACITY, ROOT, llama_server, post, save, token_ids

sys.path.insert(0, str(ROOT / 'tests/functional'))
from family_smoke import server


def messages_from_fixture(path):
    text = path.read_text(encoding='utf-8')
    if not text.startswith('<s>') or not text.endswith('assistant<|role_sep|>\n<think>'):
        raise ValueError('Unexpected frozen chat framing')
    segments = text[3:].split('<|message_sep|>\n\n')
    messages = []
    for segment in segments[:-1]:
        role, content = segment.split('<|role_sep|>\n', 1)
        if role == 'assistant':
            if not content.startswith('<think></think>\n\n'):
                raise ValueError('Unexpected history thought block')
            content = content[len('<think></think>\n\n'):]
        if role not in ('system', 'user', 'assistant'):
            raise ValueError(role)
        messages.append({'role': role, 'content': content})
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=['gufo', 'llama'], required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--depth', type=int, default=8192)
    args = parser.parse_args()
    for key in ('binary', 'model', 'inputs', 'output'):
        setattr(args, key, getattr(args, key).resolve())
    args.mode = 'mtp3'
    args.output.mkdir(parents=True, exist_ok=False)
    with args.binary.open('rb') as binary:
        binary_sha256 = hashlib.file_digest(binary, 'sha256').hexdigest()
    save(args.output / 'metadata.json', {
        'engine': args.engine, 'binary': str(args.binary), 'binary_sha256': binary_sha256,
        'model': str(args.model), 'capacity': CAPACITY, 'mode': args.mode,
        'depth': args.depth, 'temperature': 0, 'max_tokens': 8192,
        'reasoning': True, 'language_filter': False, 'natural_eos': True,
        'timing_scope': 'Full HTTP request from empty model state; excludes model load.',
    })
    manager = (llama_server(args, args.output) if args.engine == 'llama' else
               server(args.binary, 'llm', args.model,
                      ['--context', str(CAPACITY), '--served-model-name', 'gigachat4',
                       '--sessions', '1', '--cache-ram-bytes', 'off', '--temperature', '0',
                       '--speculative', 'mtp', '--giga-mtp-tokens', '3'],
                      args.output / 'server.log', 300))
    results = {}
    with manager as base:
        for task in ('prose', 'code'):
            source = args.inputs / f'{args.depth}-{task}'
            payload = {'model': 'gigachat4', 'messages': messages_from_fixture(source / 'prompt.txt'),
                       'temperature': 0, 'seed': 1, 'max_tokens': 8192, 'stream': True,
                       'cache_prompt': False,
                       'stream_options': {'include_usage': True},
                       'chat_template_kwargs': {'enable_thinking': True, 'reasoning': True}}
            folder = args.output / task
            folder.mkdir()
            save(folder / 'request.json', payload)
            started = time.perf_counter()
            content, reasoning, usage, finish = [], [], None, None
            first = None
            with (folder / 'events.jsonl').open('w', encoding='utf-8') as events:
                with post(base, '/v1/chat/completions', payload) as response:
                    for line in response:
                        if not line.startswith(b'data: ') or line[6:].strip() == b'[DONE]':
                            continue
                        item = json.loads(line[6:])
                        elapsed = time.perf_counter() - started
                        events.write(json.dumps({'elapsed_s': elapsed, 'data': item}, ensure_ascii=False) + '\n')
                        if item.get('error'):
                            raise RuntimeError(item['error'])
                        for choice in item.get('choices', []):
                            delta = choice.get('delta', {})
                            c = delta.get('content') or ''
                            r = delta.get('reasoning_content') or delta.get('reasoning') or ''
                            if (c or r) and first is None:
                                first = elapsed
                            content.append(c)
                            reasoning.append(r)
                            finish = choice.get('finish_reason') or finish
                        usage = item.get('usage') or usage
            result = {'task': task, 'engine': args.engine, 'max_tokens': 8192,
                      'finish_reason': finish, 'wall_s': time.perf_counter() - started,
                      'ttft_s': first, 'usage': usage}
            (folder / 'answer.txt').write_text(''.join(content), encoding='utf-8')
            (folder / 'reasoning.txt').write_text(''.join(reasoning), encoding='utf-8')
            save(folder / 'result.json', result)
            expected = len(token_ids(source / 'tokens.txt'))
            if not usage or usage['prompt_tokens'] != expected:
                raise RuntimeError(f'API framing mismatch: expected {expected} tokens; got {usage}')
            results[task] = result
            save(args.output / 'results.json', results)
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
