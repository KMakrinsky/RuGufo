"""Launcher contracts: persisted presets and model-specific command arguments."""
import re
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/gui'))
from command import build_command
from presets import load_document, resolved_settings, save_document
try:
    from server import create_app
except ModuleNotFoundError as error:
    if error.name not in ('flask', 'werkzeug'):
        raise
    print('SKIP: install tools/gui/requirements.txt to test the launcher')
    sys.exit(77)


class LauncherTest(unittest.TestCase):
    def test_preset_roundtrip_and_embedded_mtp(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'launcher.json'
            document = load_document(path)
            settings = resolved_settings(document)
            self.assertEqual(settings['model_family'], 'gigachat4')
            save_document(path, document)
            self.assertEqual(load_document(path), document)
            for width in (1, 3, 7):
                cmd = build_command(settings | {'draft_tokens': width})
                self.assertEqual(cmd[cmd.index('--giga-mtp-tokens') + 1], str(width))
                self.assertNotIn('--draft-tokens', cmd)
                self.assertNotIn('--mtp-model', cmd)
                self.assertEqual(cmd[cmd.index('--cache-ram-bytes') + 1], 'off')
            self.assertNotIn('--giga-mtp-tokens', build_command(settings | {'speculative': 'off'}))

    def test_other_models_keep_their_draft_inputs(self):
        qwen = build_command({'model_family': 'qwen4_35b_a3b', 'speculative': 'dflash2'})
        self.assertIn('--dflash-model', qwen)
        self.assertNotIn('--mtp-model', qwen)
        flash = build_command({'model_family': 'qwen38_flash_next', 'speculative': 'mtp', 'draft_tokens': 5})
        self.assertIn('--mtp-model', flash)
        self.assertEqual(flash[flash.index('--draft-tokens') + 1], '5')

    def test_browser_settings_and_request_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            # These routes must never need to spawn an engine process.
            app = create_app(Path(folder) / 'launcher.json', object(), threading.Event())
            client = app.test_client()
            page = client.get('/')
            self.assertEqual(page.status_code, 200)
            self.assertIn(b'RuGufo', page.data)
            token = re.search(rb'name="gufo-token" content="([^"]+)"', page.data)[1].decode()
            self.assertEqual(client.get('/api/settings').status_code, 403)
            response = client.get('/api/settings', headers={'X-Gufo-Token': token})
            self.assertEqual(response.status_code, 200)
            body = response.get_json()
            self.assertIn('gigachat4', body['families'])
            self.assertEqual(body['document']['selected_preset'], 'gigachat4-mtp')


if __name__ == '__main__':
    unittest.main()
