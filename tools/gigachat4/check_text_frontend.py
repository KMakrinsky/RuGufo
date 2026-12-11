"""Compare native text encoding with pinned llama.cpp and the author's Jinja.

Loads vocabulary only; never loads model weights onto the GPU.
"""
import argparse
import ast
import json
from pathlib import Path
import subprocess

from jinja2.sandbox import ImmutableSandboxedEnvironment


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--native', type=Path, required=True)
    ap.add_argument('--llama-tokenize', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    source = root / 'docs/internal/models/gigachat4/references/GigaChat4-37B-A4B__chat_template.jinja'
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=['jinja2.ext.loopcontrols'])
    env.filters['tojson'] = lambda value, **kw: json.dumps(value, **kw)
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    template = env.from_string(source.read_text(encoding='utf-8'))
    cases = [
        ('raw', 'Привет, Ёжик! РОССИЯ и Русский язык. 1234567\n\n'),
        ('raw', "I'm writing some CODE: def f(x): return x + 1\r\n  \t\n"),
        ('raw', 'е\u0308 e\u0301 🙂 中文 <|role_sep|> </s>\x00 конец'),
        ('special', '<s>user<|role_sep|>\nПроверка.<|message_sep|>\n\nassistant<|role_sep|>\n<think>'),
        ('reasoning', 'Объясни разницу между средним и медианой.'),
        ('instant', 'Сколько будет 17 + 25?'),
        ('history', 'Теперь проверь таблицу: 10, 12, 14.'),
    ]
    results = []
    for i, (mode, content) in enumerate(cases):
        path = a.output / f'{i:02d}-{mode}.txt'
        path.write_text(content, encoding='utf-8', newline='')
        actual = subprocess.run([str(a.native), str(a.model), mode, str(path)],
                                check=True, capture_output=True)
        ids = ast.literal_eval(actual.stdout.decode('utf-8'))
        if mode not in ('raw', 'special'):
            messages = []
            if mode == 'history':
                messages = [{'role': 'system', 'content': ''},
                            {'role': 'user', 'content': 'Первый вопрос'},
                            {'role': 'assistant', 'content': 'Первый ответ',
                             'reasoning_content': 'Проверка'}]
            messages.append({'role': 'user', 'content': content})
            rendered = template.render(messages=messages, tools=[], reasoning=mode != 'instant',
                                       add_generation_prompt=True, bos_token='<s>', eos_token='</s>')
            actual_render = Path(str(path) + '.rendered').read_bytes().decode('utf-8')
            if actual_render != rendered:
                raise AssertionError(f'Author template mismatch in {mode}')
            path = a.output / f'{i:02d}-reference.txt'
            path.write_text(rendered, encoding='utf-8', newline='')
        command = [str(a.llama_tokenize), '-m', str(a.model), '-f', str(path),
                   '--ids', '--no-bos', '--log-disable']
        if mode == 'raw':
            command.append('--no-parse-special')
        reference = subprocess.run(command, check=True, capture_output=True)
        expected = ast.literal_eval(reference.stdout.decode('utf-8'))
        if ids != expected:
            (a.output / f'{i:02d}-mismatch.json').write_text(
                json.dumps({'actual': ids, 'expected': expected}), encoding='utf-8')
            raise AssertionError(f'Token ID mismatch in {mode}')
        results.append({'mode': mode, 'tokens': len(ids), 'exact': True})
    (a.output / 'result.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'PASS: {len(results)} independent text/template fixtures')


if __name__ == '__main__':
    main()
