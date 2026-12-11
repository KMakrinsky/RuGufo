"""Validate and summarize a complete 0–64K Russian preview benchmark."""
import argparse
import json
from pathlib import Path

from preview_research import save

DEPTHS = (0, 2048, 4096, 8192, 16384, 32768, 65536)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    rows, parity = {}, []
    for engine in ('gufo', 'llama'):
        for mode in ('off', 'mtp3'):
            for task in ('prose', 'code'):
                for depth in DEPTHS:
                    folder = args.results / f'{engine}-{mode}' / f'{depth}-{task}'
                    point = json.loads((folder / 'point.json').read_text(encoding='utf-8'))
                    result = point['result']
                    if result['generated_tokens'] != 512:
                        raise ValueError(f'Incomplete output: {folder}')
                    row = {'engine': engine, 'mode': mode, 'task': task,
                           'nominal_depth': depth, 'actual_depth': point['case']['depth'],
                           **{key: result[key] for key in (
                               'pp_tokens', 'pp_s', 'pp_tps', 'decode_s', 'tg_tps',
                               'prefix_s', 'incremental_ttft_s', 'cold_ttft_estimate_s',
                               'budget_wall_s', 'draft_tokens', 'draft_accepted')}}
                    row['acceptance'] = (row['draft_accepted'] / row['draft_tokens']
                                         if row['draft_tokens'] else None)
                    row['unobserved_token_ids'] = result.get('token_id_holes', [])
                    rows[engine, mode, task, depth] = row
                    if mode == 'mtp3':
                        check = json.loads((folder / 'speculation-parity.json').read_text())
                        if engine == 'gufo' and not check['tokens_equal']:
                            raise ValueError(f'Native MTP parity failure: {folder}')
                        parity.append(check)
    save(args.results / 'summary.json', {'measurements': list(rows.values()), 'parity': parity})
    lines = ['# Численные результаты', '',
             'Скорости в токенах/с. В каждой паре сначала RuGufo, затем llama.cpp.',
             'TTFT от пустого состояния и время до 512 токенов включают построение',
             'всего префикса, но исключают загрузку весов. Это не время завершённого решения.',
             'Для llama.cpp время от нуля оценено суммой обработки префикса и измеренного',
             'запроса, а не отдельным холодным API-прогоном. Полные решения проверены отдельно.', '',
             'Потоковый ответ этой llama.cpp может пропускать ID при буферизации',
             'UTF-8. Неизвестные ID отмечены `null`, а не восстановлены догадкой.',
             'Счётчик движка подтверждает все 512 сгенерированных токенов;',
             'позиции пропусков сохраняются в `summary.json`.', '']
    for task, title in (('prose', 'Русская записка и таблица'), ('code', 'Задача на Python')):
        for mode, label in (('off', 'без MTP'), ('mtp3', 'MTP=3')):
            lines += [f'## {title}, {label}', '',
                      '| Контекст | PP | TG | TTFT от нуля, с | До 512 токенов, с |',
                      '|---|---:|---:|---:|---:|']
            for depth in DEPTHS:
                pair = [rows[engine, mode, task, depth] for engine in ('gufo', 'llama')]
                values = [' / '.join(f'{r[key]:.{digits}f}' for r in pair)
                          for key, digits in (('pp_tps', 0), ('tg_tps', 1),
                                              ('cold_ttft_estimate_s', 2), ('budget_wall_s', 2))]
                lines.append(f'| {depth // 1024}K | ' + ' | '.join(values) + ' |')
            lines.append('')
    lines += ['## Принятие черновиков', '',
              'Доля принятых токенов от фактически предложенных. Ширина ограничена тремя;',
              'у llama.cpp фактическое число предложений может уменьшать контроллер.', '',
              '| Контекст | RuGufo, текст | llama.cpp, текст | RuGufo, Python | llama.cpp, Python |',
              '|---|---:|---:|---:|---:|']
    for depth in DEPTHS:
        values = [f"{rows[engine, 'mtp3', task, depth]['acceptance']:.1%}"
                  for task in ('prose', 'code') for engine in ('gufo', 'llama')]
        lines.append(f'| {depth // 1024}K | ' + ' | '.join(values) + ' |')
    (args.results / 'tables.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Validated {len(rows)} measurements and {len(parity)} paired token checks')


if __name__ == '__main__':
    main()
