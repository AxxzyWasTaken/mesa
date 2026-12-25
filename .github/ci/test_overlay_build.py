#!/usr/bin/env python3
"""Which builds may add to the compiler cache that later builds restore."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap
import threading
import unittest

WORKFLOW = Path(__file__).resolve().parents[1] / 'workflows/overlay-build.yml'
STEP = 'Check that the commit is on a branch of the source repository'


class CompilerCache(unittest.TestCase):
    def jobs(self):
        text = WORKFLOW.read_text().split('\njobs:\n', 1)[1]
        return {name: re.findall(r'^      - (.*?)(?=^      - |\Z)', body, re.M | re.S)
                for name, body in re.findall(r'^  (\w+):\n(.*?)(?=^  \w+:\n|\Z)', text, re.M | re.S)}

    def index(self, steps, text):
        found = [i for i, step in enumerate(steps) if text in step]
        self.assertEqual(len(found), 1, text)
        return found[0]

    def test_the_origin_is_checked_before_the_build_and_decides_the_save(self):
        for name, steps in self.jobs().items():
            with self.subTest(job=name):
                build = next(i for i, step in enumerate(steps) if re.match('name: Build', step))
                self.assertLess(self.index(steps, STEP), build)
                self.assertFalse([step for step in steps if 'uses: actions/cache@' in step])
                saves = [step for step in steps[build:] if 'actions/cache/save@' in step]
                self.assertEqual(len(saves), 1)
                self.assertIn("if: steps.origin.outputs.own == 'true'", saves[0])

    def own(self, script, replies):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                reply = next((value for key, value in replies.items() if key in self.path), None)
                self.send_response(200 if reply is not None else 404)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *_):
                pass
        server = HTTPServer(('127.0.0.1', 0), Handler)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as root:
            git = ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c', 'commit.gpgsign=false']
            subprocess.run(['git', 'init', '-q', 'src'], cwd=root, check=True)
            subprocess.run([*git, 'commit', '-q', '--allow-empty', '-m', 't'], cwd=root + '/src', check=True)
            output = Path(root, 'output')
            subprocess.run(['bash', '-c', script], cwd=root, check=True, capture_output=True, env={
                **os.environ, 'GITHUB_OUTPUT': str(output), 'GH_TOKEN': 'x', 'SOURCE': 'o/r', 'TRUNK': 'trunk',
                'GITHUB_API_URL': 'http://127.0.0.1:%d' % server.server_port})
            return output.read_text()

    def test_only_commits_of_the_repository_are_its_own(self):
        for name, steps in self.jobs().items():
            script = textwrap.dedent(steps[self.index(steps, STEP)].split('run: |\n', 1)[1])
            for case, replies, want in (
                    ('branch head', {'branches-where-head': [{'name': 'b'}]}, 'true'),
                    ('older trunk commit', {'branches-where-head': [], 'compare/trunk...': {'status': 'behind'}}, 'true'),
                    ('fork', {'branches-where-head': [], 'compare/trunk...': {'status': 'diverged'}}, 'false'),
                    ('fork on top of trunk', {'branches-where-head': [], 'compare/trunk...': {'status': 'ahead'}}, 'false'),
                    ('failed lookup', {}, 'false')):
                with self.subTest(job=name, case=case):
                    self.assertEqual(self.own(script, replies), f'own={want}\n')


if __name__ == '__main__':
    unittest.main()
