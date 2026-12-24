"""Offline contract tests for the optional queue. No live model calls or remote writes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from automation import propose


EXAMPLE = {
    'module': 'def analyze(report):\n    return report["held_out"]',
    'tests': '''import unittest
from analysis import analyze

class Check(unittest.TestCase):
    def test_size(self):
        self.assertEqual(analyze({"held_out": 2}), 2)
'''
}


class ProposalTests(unittest.TestCase):
    def test_validation(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for payload in ['def other(): pass', 'invalid python(', '# PRIVATE KEY']:
                with self.assertRaises((ValueError, SyntaxError)):
                    propose.check(dict(EXAMPLE, module=payload), folder)
            propose.check(EXAMPLE, folder)
            self.assertEqual(len(list(folder.glob('*.py'))), 2)
            with patch.object(propose, 'run') as run:
                run.return_value.stderr = 'Ran 0 tests in 0.01s\nOK'
                with self.assertRaises(RuntimeError):
                    propose.test_in_container(folder)
                run.return_value.stderr = 'Ran 1 test in 0.01s\nOK\n'
                propose.test_in_container(folder)

    @unittest.skipUnless(os.getenv('CHECK_DOCKER') == '1', 'Set CHECK_DOCKER=1 to use Docker')
    def test_real_container(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            propose.check(EXAMPLE, folder)
            (folder / 'metrics.json').write_text('{}')
            propose.test_in_container(folder)

    def test_queue(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            tasks = {'a1': 'one', 'a2': 'two'}
            self.assertEqual(propose.choose(tasks, {'feature/a1'}, root), ('a2', 'two'))
            target = root / 'extensions/a2'
            target.mkdir(parents=True)
            (target / 'analysis.py').touch()
            self.assertIsNone(propose.choose(tasks, {'feature/a1'}, root))
            with self.assertRaises(ValueError):
                propose.choose({'../': 'task'}, set(), root)

    def test_push_new_branch_to_local_fixture(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            remote = root / 'test.git'
            source = root / 'source'
            source.mkdir()
            def git(*args):
                return subprocess.check_output(['git', *args], cwd=source, text=True).strip()

            git('init', '-q', '-b', 'main')
            git('init', '-q', '--bare', '-b', 'main', str(remote))
            git('remote', 'add', 'origin', str(remote))
            (source / 'automation').mkdir()
            (source / 'reports').mkdir()
            (source / 'automation/tasks.json').write_text(json.dumps({'example': 'test task'}))
            (source / 'reports/metrics.json').write_text('{}')
            git('add', '.')
            git('-c', 'user.name=Test', '-c', 'user.email=test@example.org', 'commit', '-qm', 'init')
            git('push', '-q', 'origin', 'main')
            original = git('rev-parse', 'main')
            real_run = propose.run

            def run(args, cwd, **kwargs):
                if args[0] == 'docker':
                    # Execute only the fixed fixture above, never model output.
                    if args[1] == 'image':
                        return
                    return real_run([sys.executable, '-m', 'unittest', '-v', 'test_analysis'],
                                    cwd, capture_output=True)
                if args[:2] == ['git', 'commit']:
                    args = ['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.org', *args[1:]]
                return real_run(args, cwd, **kwargs)

            def generate(folder, goal):
                (folder / 'schema.json').touch()
                (folder / 'proposal.json').touch()
                return EXAMPLE

            with patch.object(propose, 'ROOT', source), patch.object(propose, 'REPOSITORY', str(remote)), \
                    patch.object(propose, 'generate', side_effect=generate) as model, \
                    patch.object(propose, 'run', side_effect=run), patch.object(sys, 'argv', ['propose.py']):
                propose.main()
                self.assertFalse(model.called)
                sys.argv.append('--push')
                propose.main()
                propose.main()
                self.assertEqual(model.call_count, 1)
            self.assertEqual(git('ls-remote', 'origin', 'refs/heads/main').split()[0], original)
            self.assertIn('refs/heads/feature/example', git('ls-remote', 'origin'))
