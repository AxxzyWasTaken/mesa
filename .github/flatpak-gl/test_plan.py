#!/usr/bin/env python3
"""Offline tests of plan.py on a small history:

    base - shipped - fix - tip          aurora-wip
              |  `- pick                release/27.0.0
              `---- stale               release/26.0.0, cut and left earlier
    fork: a commit no branch of ours has
"""
import contextlib
import io
import json
import sys
import unittest
import urllib.error
from unittest import mock

import plan

NAMES = ('base', 'shipped', 'fix', 'tip', 'pick', 'stale', 'rtb', 'fork')
SHA = {name: f'{number:040x}' for number, name in enumerate(NAMES, 1)}
PARENT = {'shipped': 'base', 'fix': 'shipped', 'tip': 'fix', 'pick': 'shipped',
          'stale': 'base', 'rtb': 'base', 'fork': 'base'}
# Committed on this day of the month.
DAY = {'base': 1, 'stale': 2, 'rtb': 3, 'shipped': 4, 'fix': 5, 'pick': 6, 'tip': 7, 'fork': 8}
HEADS = {'aurora-wip': 'tip', 'rtb-1': 'rtb',
         'release/26.0.0': 'stale', 'release/27.0.0': 'pick'}
NAME = {sha: name for name, sha in SHA.items()}


def history(name):
    commits = [name]
    while name in PARENT:
        name = PARENT[name]
        commits.append(name)
    return commits


def resolve(ref):
    name = HEADS.get(ref) or NAME.get(ref)
    if name is None:
        error = urllib.error.HTTPError(ref, 404, 'Not Found', {}, io.BytesIO())
        error.close()
        raise error
    return name


def api(path):
    """The GitHub endpoints plan.py uses for Mesa."""
    path = path.removeprefix('mesa/').split('?')[0]
    if path.startswith('compare/'):
        base, head = map(resolve, path.removeprefix('compare/').split('...'))
        if base == head:
            return {'status': 'identical'}
        if base in history(head):
            return {'status': 'ahead'}
        return {'status': 'behind' if head in history(base) else 'diverged'}
    if path.startswith('commits/'):
        day = DAY[resolve(path.removeprefix('commits/'))]
        return {'commit': {'committer': {'date': f'2026-12-{day:02}T00:00:00Z'}}}
    if path.startswith('git/matching-refs/'):
        prefix = 'refs/' + path.removeprefix('git/matching-refs/')
        return [{'ref': f'refs/heads/{branch}', 'object': {'sha': SHA[name]}}
                for branch, name in HEADS.items() if f'refs/heads/{branch}'.startswith(prefix)]
    raise AssertionError(f'unexpected request: {path}')


class PlanTest(unittest.TestCase):
    def setUp(self):
        plan.release_heads.cache_clear()
        for name, value in {'api': api, 'published': lambda commit, libva: False,
                            'libva_pin': lambda: ('libva', 'sha256')}.items():
            patch = mock.patch.object(plan, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def run_plan(self, *args):
        out = io.StringIO()
        with (mock.patch.object(sys, 'argv', ['plan.py', *args]),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO())):
            plan.main()
        return [NAME[payload['commit']] for payload in json.loads(out.getvalue())]

    def test_commits_on_our_branches_are_built(self):
        for name in ('tip', 'fix', 'base', 'rtb', 'pick', 'stale'):
            with self.subTest(name):
                self.assertEqual(self.run_plan('--commit', SHA[name]), [name])

    def test_other_commits_are_refused(self):
        for commit in (SHA['fork'], 'f' * 40, SHA['tip'][:12], 'release/27.0.0'):
            with self.subTest(commit), self.assertRaises(SystemExit) as error:
                self.run_plan('--commit', commit)
            self.assertEqual(error.exception.code, 2)

    def test_pinned_commits_are_built_only_from_our_branches(self):
        pins = [SHA['pick'], SHA['fork'], SHA['tip']]
        with mock.patch.object(plan, 'pinned_commits', lambda: pins):
            self.assertEqual(self.run_plan(), ['pick', 'tip'])

    def test_without_release_branches(self):
        with mock.patch.dict(HEADS):
            del HEADS['release/26.0.0'], HEADS['release/27.0.0']
            self.assertTrue(plan.on_our_branch(SHA['tip']))
            self.assertFalse(plan.on_our_branch(SHA['pick']))

    def test_newer(self):
        for shipped, commit, expected in (
                ('shipped', 'tip', True),    # along aurora-wip
                ('shipped', 'pick', True),   # onto a release branch
                ('pick', 'tip', True),       # from a release to a later commit
                ('pick', 'fix', False),      # older than the shipped release
                ('pick', 'stale', False),    # a retired release
                ('tip', 'shipped', False),
                ('tip', 'tip', False)):
            with self.subTest(shipped=shipped, commit=commit):
                self.assertEqual(plan.newer(SHA[shipped], SHA[commit]), expected)
        self.assertFalse(plan.newer(None, SHA['tip']))


if __name__ == '__main__':
    unittest.main()
