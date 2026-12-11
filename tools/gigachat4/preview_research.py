"""Reproducible Russian prepared-context comparison on the shipped executables.

Run one engine/mode at a time; completed points are retained and can be resumed.
No model conversion, pagefile changes, or system-wide process management.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
CAPACITY = 73728


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def post(base, route, payload):
    return urllib.request.urlopen(urllib.request.Request(
        base + route, json.dumps(payload, ensure_ascii=False).encode(),
        {'Content-Type': 'application/json'}), timeout=1800)


def token_ids(path):
    return list(map(int, path.read_text().split()))


def hidden_process(command, log, cwd):
    return subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


@contextlib.contextmanager
def llama_server(args, root):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    command = [str(args.binary), '-m', str(args.model), '-c', str(CAPACITY),
               '-np', '1', '-ngl', '99', '-b', '2048', '-ub', '512', '-t', '8',
               '--fit', 'off', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16',
               '--cache-ram', '0', '--cache-reuse', '0', '--no-context-shift',
               '--host', '127.0.0.1', '--port', str(port),
               '--spec-type', 'draft-mtp' if args.mode == 'mtp3' else 'none']
    if args.mode == 'mtp3':
        command += ['--spec-draft-n-max', '3']
    save(root / 'launch.json', {'command': command})
    with (root / 'server.log').open('w', encoding='utf-8') as log:
        proc = hidden_process(command, log, args.binary.parent)
        try:
            deadline = time.monotonic() + 300
            while True:
                if proc.poll() is not None:
                    raise RuntimeError('llama.cpp exited during loading; see server.log')
                try:
                    with urllib.request.urlopen(base + '/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except Exception:
                    if time.monotonic() > deadline:
                        raise TimeoutError('llama.cpp loading exceeded 300 seconds')
                    time.sleep(.5)
            yield base
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def append_llama_tokens(ids, item):
    new = item.get('tokens', [])
    if not new:
        return
    reported = item.get('tokens_predicted', len(ids) + len(new))
    gap = reported - len(ids) - len(new)
    # This pinned llama server buffers incomplete UTF-8 text, but sends only
    # the final token ID when that text becomes valid. Keep those unknown IDs
    # explicit; engine n_gen still counts the real generated tokens correctly.
    if gap < 0 or gap > 3 or (gap and not any(ord(c) > 127 for c in item.get('content', ''))):
        raise RuntimeError(f'Unexpected streamed token counter gap: {gap}')
    ids.extend([None] * gap)
    ids.extend(new)


def token_parity(actual, other, engine, case):
    missing = [i for i, (a, b) in enumerate(zip(actual, other)) if a is None or b is None]
    differences = [i for i, (a, b) in enumerate(zip(actual, other))
                   if a is not None and b is not None and a != b]
    common = next((i for i, (a, b) in enumerate(zip(actual, other))
                   if a is None or b is None or a != b), min(len(actual), len(other)))
    return {'engine': engine, 'case': case,
            'tokens_equal': (actual == other if not missing else False if differences else None),
            'common_prefix_tokens': common, 'length': len(actual),
            'token_trace_complete': not missing, 'unobserved_positions': missing,
            'first_known_difference': differences[0] if differences else None}


def llama_request(base, tokens, count, reuse, folder, ignore_eos=True):
    folder.mkdir(parents=True, exist_ok=True)
    payload = {'prompt': tokens, 'n_predict': count, 'temperature': 0, 'seed': 1,
               'repeat_penalty': 1, 'cache_prompt': reuse, 'stream': True,
               'return_tokens': True, 'ignore_eos': ignore_eos}
    if ignore_eos:
        # Match RuGufo's two end markers, including the message separator.
        payload['logit_bias'] = [[2, False], [128001, False]]
    save(folder / 'request.json', payload)
    started = time.perf_counter()
    ids, text, timings, first_s, end = [], [], [], None, None
    with (folder / 'events.jsonl').open('w', encoding='utf-8') as events:
        with post(base, '/completion', payload) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                item = json.loads(line[6:])
                elapsed = time.perf_counter() - started
                events.write(json.dumps({'elapsed_s': elapsed, 'data': item},
                                        ensure_ascii=False) + '\n')
                if item.get('error'):
                    raise RuntimeError(item['error'])
                new = item.get('tokens', [])
                if new and first_s is None:
                    first_s = elapsed
                append_llama_tokens(ids, item)
                if new:
                    timings.append([len(ids), elapsed])
                text.append(item.get('content', ''))
                if item.get('stop'):
                    end = item
    if end is None or first_s is None:
        raise RuntimeError('Missing reference tokens/final timings')
    result = {'tokens': ids, 'timings': end['timings'], 'ttft_s': first_s,
              'wall_s': time.perf_counter() - started, 'events': timings,
              'stop_type': end.get('stop_type'), 'stopped_eos': end.get('stopped_eos'),
              'token_id_holes': [i for i, token in enumerate(ids) if token is None]}
    save(folder / 'result.json', result)
    (folder / 'answer.txt').write_text(''.join(text), encoding='utf-8')
    if ignore_eos and (len(ids) != count or end['timings']['predicted_n'] != count):
        raise RuntimeError(f'Reference output length {len(ids)} != {count}')
    return result


def run_llama_point(base, case, source, folder):
    prefix = (llama_request(base, token_ids(source / 'prefix.tokens.txt'), 1,
                            False, folder / 'prefix') if case['depth'] else None)
    measured = llama_request(base, token_ids(source / 'tokens.txt'), case['tg_tokens'],
                             bool(case['depth']), folder / 'measured')
    return llama_point_result(case, prefix, measured)


def llama_point_result(case, prefix, measured):
    timing = measured['timings']
    replay = timing['prompt_n'] - case['pp_tokens']
    if not 0 <= replay <= 32 or abs(timing['cache_n'] - case['depth']) > 32:
        raise RuntimeError(f'Unexpected prefix replay: {timing}')
    if timing['predicted_n'] != case['tg_tokens']:
        raise RuntimeError('Reference decode token accounting changed')
    # llama's predicted_ms excludes the first token already obtained by PP.
    seconds = timing['predicted_ms'] / 1000
    prefix_s = prefix['timings']['prompt_ms'] / 1000 if prefix else 0
    return {'pp_tokens': timing['prompt_n'], 'pp_s': timing['prompt_ms'] / 1000,
            'pp_tps': timing['prompt_per_second'], 'decode_s': seconds,
            'tg_tps': (case['tg_tokens'] - 1) / seconds,
            'generated_tokens': timing['predicted_n'], 'tokens': measured['tokens'],
            'token_id_holes': measured.get('token_id_holes', []),
            'prefix_s': prefix_s, 'incremental_ttft_s': measured['ttft_s'],
            'cold_ttft_estimate_s': prefix_s + measured['ttft_s'],
            'budget_wall_s': prefix_s + measured['wall_s'], 'replayed_tokens': replay,
            'draft_tokens': timing.get('draft_n', 0),
            'draft_accepted': timing.get('draft_n_accepted', 0),
            'first_eos_index': next((i for i, t in enumerate(measured['tokens'])
                                     if t in (2, 128001)), None)}


def run_gufo_point(args, case, source, folder):
    path = folder / 'input.txt'
    path.write_bytes((source / 'tokens.txt').read_bytes())
    command = [str(args.binary), 'bench', '-m', str(args.model),
               '-p', str(case['pp_tokens']), '-n', str(case['tg_tokens']),
               '-d', str(case['depth']), '-r', '1', '--temperature', '0',
               '--seed', '1', '--speculative', 'mtp' if args.mode == 'mtp3' else 'off',
               '--giga-bench-input', str(path)]
    if args.mode == 'mtp3':
        command += ['--mtp-model', str(args.model), '--giga-mtp-tokens', '3']
    save(folder / 'launch.json', {'command': command})
    with (folder / 'process.log').open('w', encoding='utf-8') as log:
        proc = hidden_process(command, log, ROOT)
        try:
            code = proc.wait(timeout=1800)
        except BaseException:
            proc.terminate()
            proc.wait(timeout=15)
            raise
    if code:
        raise RuntimeError(f'RuGufo exited {code}; see {folder}/process.log')
    records = [line.removeprefix('GIGA_BENCH ') for line in
               (folder / 'process.log').read_text(encoding='utf-8').splitlines()
               if line.startswith('GIGA_BENCH ')]
    if len(records) != 1:
        raise RuntimeError('Expected exactly one RuGufo benchmark record')
    result = json.loads(records[0])
    if result['pp_tokens'] != case['pp_tokens'] or result['generated_tokens'] != case['tg_tokens']:
        raise RuntimeError('RuGufo token accounting mismatch')
    if result['mtp_width'] != (3 if args.mode == 'mtp3' else 0):
        raise RuntimeError('RuGufo actual MTP width mismatch')
    result['cold_ttft_estimate_s'] = result['cold_ttft_s']
    result['budget_wall_s'] = result['cold_task_s']
    result['incremental_ttft_s'] = result['cold_ttft_s'] - result['prefix_s']
    return result


def save_figure(fig, destination):
    # Readers of a displayed chart can hold the destination open on Windows.
    # Render a new file first; never truncate the last complete figure.
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.chart-',
                                     suffix=destination.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        fig.savefig(temporary, format=destination.suffix[1:], dpi=160)
        for attempt in range(5):
            try:
                temporary.replace(destination)
                return
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(.2)
    finally:
        temporary.unlink(missing_ok=True)


def plots(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    data = [json.loads(p.read_text(encoding='utf-8'))
            for p in output.glob('*/*/point.json')]
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    for mode in ('off', 'mtp3'):
        for task in ('prose', 'code'):
            rows = [r for r in data if r['mode'] == mode and r['case']['task'] == task]
            if not rows:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
            for engine, label, color in [('gufo', 'RuGufo', '#2878db'),
                                          ('llama', 'llama.cpp', '#f46832')]:
                selected = sorted((r for r in rows if r['engine'] == engine),
                                  key=lambda r: r['case']['nominal_depth'])
                for ax, metric in zip(axes, ('pp_tps', 'tg_tps')):
                    ax.plot([r['case']['nominal_depth'] for r in selected],
                            [r['result'][metric] for r in selected],
                            '-o', color=color, label=label, linewidth=2.2)
            for ax, title in zip(axes, ('PP — обработка промпта', 'TG — генерация')):
                ax.set_xscale('linear')
                ax.set_xticks([0, 2048, 4096, 8192, 16384, 32768, 65536],
                              ['0', '2K', '4K', '8K', '16K', '32K', '64K'])
                ax.tick_params(axis='x', labelsize=9, labelrotation=45)
                ax.set_xlabel('Глубина контекста, токены')
                ax.set_ylabel('Скорость, токенов/с')
                ax.set_title(title)
                ax.set_ylim(bottom=0)
                ax.grid(alpha=.18)
                ax.spines[['top', 'right']].set_visible(False)
                ax.legend(frameon=False)
            task_label = 'задача на русский текст и таблицу' if task == 'prose' else 'задача на Python, русский промпт'
            mode_label = 'без MTP' if mode == 'off' else 'MTP = 3'
            fig.suptitle(f'GigaChat4-37B-A4B · Q4_K_M · {mode_label}\n{task_label}')
            fig.text(.5, .015, 'PP ≈ 2048 новых токенов поверх контекста · первые 512 токенов, включая reasoning\n'
                     f'Один прогон на точку · готово {len(rows)}/14 точек · ёмкость 72K',
                     ha='center', color='#555', fontsize=9)
            fig.tight_layout(rect=(0, .10, 1, .9))
            try:
                for suffix in ('png', 'svg'):
                    save_figure(fig, figures / f'{task}-{mode}.{suffix}')
            finally:
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=['gufo', 'llama'], required=True)
    parser.add_argument('--mode', choices=['off', 'mtp3'], required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-depth', type=int, default=65536)
    args = parser.parse_args()
    for field in ('binary', 'model', 'inputs', 'output'):
        setattr(args, field, getattr(args, field).resolve())
    root = args.output / f'{args.engine}-{args.mode}'
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.inputs / 'manifest.json').read_text(encoding='utf-8'))
    cases = [c for c in manifest['cases'] if c['nominal_depth'] <= args.max_depth
             and not (root / c['name'] / 'point.json').exists()]
    metadata = {'binary': str(args.binary), 'binary_sha256': hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                'model': str(args.model), 'model_bytes': args.model.stat().st_size,
                'model_mtime_ns': args.model.stat().st_mtime_ns, 'capacity': CAPACITY,
                'temperature': 0, 'seed': 1, 'reasoning': True, 'repetitions': 1,
                'language_filter': False, 'ignore_eos_for_speed_only': True}
    previous = root / 'environment.json'
    if previous.exists() and json.loads(previous.read_text(encoding='utf-8')) != metadata:
        raise RuntimeError('Build/settings changed: use a new output directory')
    save(previous, metadata)
    if not cases:
        plots(args.output)
        return
    manager = llama_server(args, root) if args.engine == 'llama' else contextlib.nullcontext(None)
    with manager as base:
        if base:
            warm = token_ids(args.inputs / cases[0]['name'] / 'tokens.txt')[:128]
            llama_request(base, warm, 8, False, root / 'warmup')
        for case in cases:
            folder = root / case['name']
            folder.mkdir(exist_ok=True)
            source = args.inputs / case['name']
            print(f"START {args.engine}/{args.mode}/{case['name']}", flush=True)
            started = time.perf_counter()
            result = (run_llama_point(base, case, source, folder) if base
                      else run_gufo_point(args, case, source, folder))
            if args.mode == 'mtp3' and not result['draft_tokens']:
                raise RuntimeError('Requested MTP but no proposals recorded')
            record = {'engine': args.engine, 'mode': args.mode, 'case': case,
                      'result': result, 'process_wall_s': time.perf_counter() - started}
            save(folder / 'point.json', record)
            other_mode = 'off' if args.mode == 'mtp3' else 'mtp3'
            other_path = args.output / f'{args.engine}-{other_mode}' / case['name'] / 'point.json'
            if other_path.exists():
                other = json.loads(other_path.read_text(encoding='utf-8'))['result']['tokens']
                actual = result['tokens']
                parity = token_parity(actual, other, args.engine, case['name'])
                save(folder / 'speculation-parity.json', parity)
                if args.engine == 'gufo' and actual != other:
                    (folder / 'point.json').replace(folder / 'failed-point.json')
                    raise RuntimeError(f"Native greedy MTP differs at token {parity['common_prefix_tokens']}; evidence retained")
            try:
                plots(args.output)
            except OSError as error:
                # The numerical result is already committed above. A busy chart
                # must not discard it or interrupt the remaining GPU points.
                print(f'Chart refresh deferred: {error}', flush=True)
            print(f"DONE {case['name']}: PP {result['pp_tps']:.1f}, TG {result['tg_tps']:.1f}", flush=True)


if __name__ == '__main__':
    main()
