"""Assemble a native Windows preview without copying model weights or settings.

Requires a configured/built all-model CMake tree and an embedded Python directory
with tools/gui/requirements.txt already installed in Lib/site-packages.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def copy_tree(source, target):
    if source.resolve() != target.resolve():
        shutil.copytree(source, target, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True, help='Prepared embedded Python directory')
    parser.add_argument('--hip', type=Path, required=True, help='The exact HIP SDK used for this build')
    parser.add_argument('--redist', type=Path, required=True, help='Directory with Microsoft CRT and OpenMP DLLs')
    parser.add_argument('--cmake', type=Path, required=True)
    parser.add_argument('--loom-license', type=Path, required=True)
    parser.add_argument('--research', type=Path, help='Compact benchmark directory with summary.json and four PNG figures')
    args = parser.parse_args()
    build, target = args.build.resolve(), args.output.resolve()
    if not (build / 'gufo.exe').is_file() or not (args.python / 'python.exe').is_file():
        raise ValueError('Missing built engine or embedded Python')
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(args.cmake), '--install', str(build), '--prefix', str(target)], check=True)
    binary_dir = target / 'bin'
    # CMake stages the exact linked vcpkg/HIP dependencies alongside its executable.
    for path in build.glob('*.dll'):
        if path.name.lower() == 'xrt_coreutil.dll':
            raise ValueError('XRT driver DLL must not be bundled')
        shutil.copy2(path, binary_dir / path.name)
    cache = {}
    for line in (build / 'CMakeCache.txt').read_text(encoding='utf-8').splitlines():
        if '=' in line and ':' in line and not line.startswith('//'):
            key, value = line.split('=', 1)
            cache[key.split(':', 1)[0]] = value
    # Video codecs are loaded lazily, so CMake's imported-DLL copy omits them.
    vcpkg_bin = Path(cache['VCPKG_INSTALLED_DIR']) / cache['VCPKG_TARGET_TRIPLET'] / 'bin'
    for path in vcpkg_bin.glob('*.dll'):
        shutil.copy2(path, binary_dir / path.name)
    for pattern in ('msvcp140*.dll', 'vcruntime140*.dll', 'concrt140.dll',
                    'vccorlib140.dll', 'libomp140.x86_64.dll'):
        for path in args.redist.glob(pattern):
            if not (binary_dir / path.name).exists():
                shutil.copy2(path, binary_dir / path.name)
    for name in ('rocblas', 'hipblaslt'):
        copy_tree(args.hip / 'bin' / name, binary_dir / name)
    for name in ('gufo-video-libraries.txt',):
        if (build / name).is_file():
            shutil.copy2(build / name, binary_dir / name)
    copy_tree(args.python, target / 'python')
    copy_tree(ROOT / 'tools/gui', target / 'tools/gui')
    (target / 'tools/windows').mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / 'tools/windows/start-rugufo.ps1', target / 'tools/windows/start-rugufo.ps1')
    (target / 'assets').mkdir(exist_ok=True)
    shutil.copy2(ROOT / 'assets/gufo-logo.jpg', target / 'assets/gufo-logo.jpg')
    for name in ('RuGufo.cmd', 'LICENSE', 'NOTICE', 'THIRD_PARTY_NOTICES.md'):
        shutil.copy2(ROOT / name, target / name)
    licenses = target / 'share/licenses/gufo/third-party'
    licenses.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.loom_license, licenses / 'LICENSE.hrx-system')
    for name in ('llvm-openmp-LICENSE.txt', 'llvm-openmp-version.txt'):
        if (args.redist / name).is_file():
            shutil.copy2(args.redist / name, licenses / name)
    version = (ROOT / 'version.txt').read_text(encoding='utf-8').strip()
    (target / 'READ-ME.txt').write_text(
        f'RuGufo {version} — Windows / AMD Strix Halo\n\n'
        'Запуск: дважды нажмите RuGufo.cmd. Панель: http://127.0.0.1:8091/\n'
        'Выберите пресет GigaChat4, укажите существующий Q4_K_M GGUF и нажмите Start.\n'
        'MTP встроен в этот GGUF; отдельный файл не нужен. API: http://127.0.0.1:8081/v1\n'
        'Пресет включает рассуждения и MTP=3, ставит контекст 256K, температуру 1 и top_p=1.\n'
        'Настройки: %LOCALAPPDATA%/RuGufo/launcher.json. Старый GUFO не изменяется.\n\n'
        'Гига: один сеанс, текст и инструменты; без изображений и повторного использования префикса.\n'
        'Подробности: https://github.com/KMakrinsky/RuGufo\n'
        'Веса не включены; для них действует отдельная лицензия автора модели.\n', encoding='utf-8-sig')
    subprocess.run(['python', str(ROOT / 'tools/windows/check_bundle.py'), str(binary_dir)], check=True)
    subprocess.run([str(target / 'python/python.exe'), '-c',
                    'import flask, waitress; print("Portable launcher dependencies: OK")'], check=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if args.research:
        summary = json.loads((args.research / 'summary.json').read_text(encoding='utf-8'))
        if len(summary['measurements']) != 56 or len(summary['parity']) != 28:
            raise ValueError('Refusing to package an incomplete research sweep')
        research = target / 'research'
        research.mkdir(exist_ok=True)
        for name in ('summary.json', 'tables.md', 'environment.json',
                     'prose-off.png', 'prose-mtp3.png', 'code-off.png', 'code-mtp3.png'):
            shutil.copy2(args.research / name, research / name)
        (research / 'READ-ME.txt').write_text(
            'GigaChat4 Q4_K_M: PP/TG, 0–64K, MTP off / 3. Linear context axis.\n'
            'One run per point. Full answers have documented quality limitations.\n'
            'Method, measurements and quality limits:\n'
            f'https://github.com/KMakrinsky/RuGufo/blob/{commit}/docs/internal/models/gigachat4/BENCHMARKS.md\n',
            encoding='utf-8')
    changed = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--'], cwd=ROOT).returncode
    if changed not in (0, 1):
        raise RuntimeError('Could not inspect source revision')
    build_info = {
        'source_commit': commit,
        'tracked_source_changes': bool(changed),
        'engine_version': subprocess.check_output(
            [str(binary_dir / 'gufo.exe'), '--version'], text=True).strip(),
        'hip_sdk_directory': args.hip.name,
        'cmake_version': subprocess.check_output(
            [str(args.cmake), '--version'], text=True).splitlines()[0],
        'extensions': cache.get('GUFO_EXTENSIONS'),
        'build_type': cache.get('CMAKE_BUILD_TYPE'),
        'model_weights_included': False,
        'research_included': bool(args.research),
    }
    (target / 'BUILD-INFO.json').write_text(json.dumps(build_info, indent=2), encoding='utf-8')
    manifest = {}
    for path in sorted(target.rglob('*')):
        if not path.is_file() or path.suffix in ('.pyc', '.log') or path.name == 'SHA256SUMS.json':
            continue
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        manifest[path.relative_to(target).as_posix()] = digest
    (target / 'SHA256SUMS.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Packaged {target}: {len(manifest)} files, no model weights or local configuration')


if __name__ == '__main__':
    main()
