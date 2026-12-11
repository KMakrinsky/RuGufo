"""Execute manually reviewed Python answer blocks and independent task cases.

This is a research evaluator, not a sandbox. Review the saved answer before use.
It preserves the generated implementation and tests without correcting them.
"""
import argparse
import ast
import copy
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Reviewed task-quality-*/code directory')
    args = parser.parse_args()
    folder = args.folder.resolve()
    answer = (folder / 'answer.txt').read_text(encoding='utf-8')
    blocks = re.findall(r'```python\s*\n(.*?)```', answer, re.S)
    if not blocks or 'def summarize_orders' not in blocks[0]:
        raise ValueError('Review and adapt extraction to this answer layout')
    source = folder / 'generated.py'
    full_source = '\n\n'.join(blocks)
    source.write_text(full_source, encoding='utf-8')
    test_functions = [node.name for node in ast.parse(full_source).body
                      if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]
    driver = folder / 'generated-runner.py'
    driver.write_text('import runpy\nfrom pathlib import Path\n'
                      'scope = runpy.run_path(str(Path(__file__).with_name("generated.py")))\n'
                      f'for name in {test_functions!r}:\n'
                      '    scope[name]()\n    print("OK", name)\n', encoding='utf-8')
    run = subprocess.run([sys.executable, '-I', str(driver)], cwd=folder,
                         capture_output=True, text=True, encoding='utf-8', timeout=20)
    (folder / 'generated-test.log').write_text(run.stdout + run.stderr, encoding='utf-8')
    namespace = {}
    exec(compile(blocks[0], str(source), 'exec'), namespace)
    function = namespace['summarize_orders']

    def row(id='a', amount='1.00', time='2026-12-01T10:00:00+00:00', **kwargs):
        return {'id': id, 'amount': amount, 'department': 'Север', 'status': 'paid',
                'updated_at': time, **kwargs}

    cases = [
        ('control', [row(amount='10.50', time='2026-12-01T10:00:00+03:00'),
                     row(amount='12.25', time='2026-12-01T08:00:00+00:00'),
                     row(id='b', amount='5.00', status='cancelled', department='Юг')],
         {'Север': Decimal('12.25')}, []),
        ('cancel_latest', [row(time='2026-12-01T09:00:00+00:00'), row(status='cancelled')], {}, []),
        ('out_of_order', [row(amount='9.00'), row(amount='2.00', time='2026-12-01T09:00:00+00:00')],
         {'Север': Decimal('9.00')}, []),
        ('same_instant_last', [row(amount='1', time='2026-12-01T13:00:00+03:00'), row(amount='9')],
         {'Север': Decimal('9')}, []),
        ('decimal_exact', [row(amount='0.1'), row(id='b', amount='0.2')], {'Север': Decimal('0.3')}, []),
        ('invalid_amount_isolated', [row(amount='bad'), row(id='b', amount='2')],
         {'Север': Decimal('2')}, [0]),
        ('empty', [], {}, []),
        ('missing_timestamp', [{k: v for k, v in row().items() if k != 'updated_at'}], {}, [0]),
        ('naive_timestamp', [row(time='2026-12-01T10:00:00')], {}, [0]),
        ('missing_status', [{k: v for k, v in row().items() if k != 'status'}], {}, [0]),
        ('nonfinite_nan', [row(amount='NaN')], {}, [0]),
        ('nonfinite_infinity', [row(amount='Infinity')], {}, [0]),
        ('invalid_older_version_reported', [row(amount='bad', time='2026-12-01T09:00:00+00:00'),
                                           row(amount='2')], {'Север': Decimal('2')}, [0]),
    ]
    results = []
    for name, rows, expected, error_indices in cases:
        original = copy.deepcopy(rows)
        result = {'name': name}
        try:
            value = function(rows)
            if isinstance(value, tuple):
                totals, errors = value
            else:
                totals, errors = value['totals'], value['errors']
            indices = [e['index'] if isinstance(e, dict) else e[0] for e in errors]
            reasons = [e['reason'] if isinstance(e, dict) else e[1] for e in errors]
            result.update(actual=repr(value), expected_totals=repr(expected), expected_error_indices=error_indices,
                          input_unchanged=rows == original)
            result['passed'] = (totals == expected and indices == error_indices and
                                all(isinstance(v, Decimal) for v in totals.values()) and
                                all(isinstance(s, str) and s for s in reasons) and rows == original)
        except Exception as error:
            result.update(passed=False, exception=f'{type(error).__name__}: {error}',
                          input_unchanged=rows == original)
        results.append(result)
    report = {'generated_suite_exit_code': run.returncode,
              'generated_suite_test_functions': test_functions,
              'generated_suite_stdout': run.stdout, 'generated_suite_stderr': run.stderr,
              'independent_cases': results, 'passed': sum(r['passed'] for r in results),
              'total': len(results), 'implementation_edited': False,
              'note': 'Nonfinite amounts and reporting invalid superseded rows are additional robustness probes.'}
    (folder / 'checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in (
        'generated_suite_stderr', 'independent_cases')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
