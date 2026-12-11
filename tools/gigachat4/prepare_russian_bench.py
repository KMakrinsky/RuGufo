"""Freeze Russian, author-templated pp2048/tg512 fixtures with exact shared IDs."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import subprocess

from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[2]
DEPTHS = (0, 2048, 4096, 8192, 16384, 32768, 65536)
TASKS = {
    'prose': '''Составь на русском аналитическую записку для руководителя, около 600 слов.
Таблица текущей недели (рубли):
Отдел | Выручка | Закупки | Доставка | Возвраты
Север | 125000 | 71000 | 8000 | 5000
Центр | 180000 | 99000 | 12000 | 9000
Юг | 95000 | 57000 | 6000 | 4000
Выручка уже указана после возвратов. Общие расходы недели — 18000 рублей.
Приведи таблицу маржинального дохода по отделам, общую прибыль после общих
расходов, формулы, сравнение рентабельности и три практических рекомендации.
Не придумывай внешние сведения. Разделяй факт, расчёт и предположение.
Поясни, почему нельзя ещё раз вычесть возвраты из указанной выручки.''',
    'code': '''Реши задачу на Python 3 и объясни решение по-русски.
Нужна функция summarize_orders(rows), принимающая последовательность словарей:
id, department, amount, status, updated_at. amount — строка с десятичной суммой
в рублях; updated_at — ISO 8601 с часовым поясом. Записи с одним id — версии
одного заказа: оставь самую позднюю, а при равном времени — последнюю во входе.
Сначала выбери последнюю версию, затем исключи status=cancelled. Суммы считай
через Decimal, группируй по department. Ошибочные строки верни отдельно с
индексом и причиной; они не должны ломать обработку остальных. Вход не меняй.
Приведи полную реализацию, шесть небольших тестов (повтор id, отмена, равное
время, разные часовые пояса, некорректная сумма, пустой вход), таблицу ожидаемых
результатов тестов и объяснение сложности. Чередуй пояснение, код и примеры.
Вот короткий контроль: заказ a: Север, 10.50, paid, 2026-12-01T10:00:00+03:00;
его новая версия: Север, 12.25, paid, 2026-12-01T08:00:00+00:00; заказ b:
Юг, 5.00, cancelled, 2026-12-01T09:00:00+00:00. Итог для Севера — 12.25.''',
}


def corpus(seed):
    rng = random.Random(seed)
    departments = ('Север', 'Центр', 'Юг', 'Запад', 'Восток')
    actions = ('проверка накладных', 'сверка остатков', 'контроль температуры',
               'проверка возвратов', 'обновление справочника', 'приёмка партии')
    records = []
    for i in range(5000):
        department = departments[i % len(departments)]
        records.append(f'Запись {i + 1}. Дата: 2026-11-{1 + i % 28:02d}. '
                       f'Отдел: {department}. Выполнена {rng.choice(actions)}. '
                       f'Проверено {rng.randrange(8, 210)} позиций; '
                       f'расхождений {rng.randrange(0, 7)}. '
                       f'Длительность {rng.randrange(5, 95)} минут. '
                       'Числа относятся только к этой записи. '
                       'При сводке следует различать наблюдения и причины; '
                       'причина расхождения в журнале не установлена.')
    return ' '.join(records).split()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--depths', type=int, nargs='+', default=DEPTHS)
    ap.add_argument('--append', action='store_true')
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=a.append)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=['jinja2.ext.loopcontrols'])
    env.filters['tojson'] = lambda value, **kw: json.dumps(value, **kw)
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    source = ROOT / 'docs/internal/models/gigachat4/references/GigaChat4-37B-A4B__chat_template.jinja'
    template = env.from_string(source.read_text(encoding='utf-8'))
    def render(messages, generate):
        return template.render(messages=messages, tools=[], reasoning=True,
                               add_generation_prompt=generate, bos_token='<s>', eos_token='</s>')
    def tokenize(text):
        temporary = a.output / 'tokenizer-input.txt'
        temporary.write_text(text, encoding='utf-8', newline='')
        run = subprocess.run([str(a.tokenizer), '-m', str(a.model), '-f', str(temporary),
                              '--ids', '--no-bos', '--log-disable'], capture_output=True, check=True)
        return ast.literal_eval(run.stdout.decode('utf-8'))
    def fit(make, target, upper):
        low, high = 0, upper
        while low < high:
            mid = (low + high + 1) // 2
            if len(tokenize(make(mid))) <= target:
                low = mid
            else:
                high = mid - 1
        text = make(low)
        ids = tokenize(text)
        if not target - 16 <= len(ids) <= target:
            raise ValueError(f'Could not calibrate {target}: got {len(ids)}')
        return low, text, ids
    archive = corpus(12011)
    supplement = corpus(12012)
    cases = (json.loads((a.output / 'manifest.json').read_text(encoding='utf-8'))['cases']
             if a.append else [])
    for depth in a.depths:
        def history(n):
            if depth == 0:
                return []
            return [{'role': 'user', 'content': 'Справочный журнал, синтетические данные для теста. '
                     + ' '.join(archive[:n])},
                    {'role': 'assistant', 'content': 'Журнал принят. Готов к отдельной задаче.'}]
        n, prefix_text, prefix = (fit(lambda n: render(history(n), False), depth, depth)
                                  if depth else (0, '', []))
        for task, instruction in TASKS.items():
            def full(k):
                content = ('Дополнительные справочные записи:\n' + ' '.join(supplement[:k])
                           + '\n\nЗАДАЧА. Считай только по таблице или примерам ниже; '
                           'журнал выше служит фоновым контекстом.\n' + instruction)
                return render(history(n) + [{'role': 'user', 'content': content}], True)
            _, text, ids = fit(full, len(prefix) + 2048, 2048)
            if ids[:len(prefix)] != prefix:
                raise ValueError('Shared prefix tokenization changed')
            folder = a.output / f'{depth}-{task}'
            folder.mkdir()
            for name, value in [('prompt.txt', text), ('prefix.txt', prefix_text)]:
                (folder / name).write_text(value, encoding='utf-8', newline='')
            for name, value in [('tokens.txt', ids), ('prefix.tokens.txt', prefix)]:
                (folder / name).write_text('\n'.join(map(str, value)) + '\n', encoding='ascii')
            case = {'name': folder.name, 'nominal_depth': depth, 'depth': len(prefix),
                    'pp_tokens': len(ids) - len(prefix), 'tg_tokens': 512,
                    'task': task, 'prompt_sha256': hashlib.sha256(text.encode()).hexdigest()}
            cases.append(case)
            print(json.dumps(case), flush=True)
    cases.sort(key=lambda c: (c['nominal_depth'], c['task'] != 'prose'))
    manifest = {'cases': cases, 'reasoning': True, 'temperature': 0, 'seed': 1,
                'capacity': 73728, 'repetitions': 1, 'draft_width': 3,
                'source': 'Deterministic synthetic Russian operational records; no personal data.',
                'method': 'Frozen shared history, incremental pp~2048, fixed-budget tg512. '
                          'End markers are suppressed equally in fixed-budget runs; natural-EOS task latency is measured separately.',
                'template_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
