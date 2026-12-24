"""Opt-in Mac/Linux helper. Use --push to generate and test one queued analysis extension."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'https://github.com/antonndang/churnscope-ml.git'


def run(args, cwd, *, timeout=120, **options):
    return subprocess.run(args, cwd=cwd, check=True, text=True, timeout=timeout, **options)


def choose(tasks, branches, repo):
    for slug, goal in tasks.items():
        if not re.fullmatch('[a-z][a-z0-9-]{1,40}', slug):
            raise ValueError('Invalid task slug')
        branch = 'feature/' + slug
        if branch not in branches and not (repo / 'extensions' / slug / 'analysis.py').exists():
            return slug, goal
    return None


def generate(folder, goal):
    # Only the public metrics and fixed task description are needed by the agent.
    spec = {'type': 'object', 'additionalProperties': False,
            'properties': {'module': {'type': 'string'}, 'tests': {'type': 'string'}},
            'required': ['module', 'tests']}
    (folder / 'schema.json').write_text(json.dumps(spec))
    prompt = f"""Write one small Python 3.12 analysis module and its unittest suite.
Task: {goal}
Module name: analysis.py. Implement analyze(report, ...) with a docstring and type hints.
The report is a Python dictionary loaded from the supplied metrics.json in the current folder.
Tests must import analysis and include at least one unittest.TestCase method.
Only use the standard library. No network, environment variables, private data, command
execution, writes, or dependencies. Return source strings in JSON, without Markdown.
Do not run tools or inspect the filesystem. Public example input follows.
{(folder / 'metrics.json').read_text()}"""
    run(['codex', 'exec', '--ephemeral', '--sandbox', 'read-only', '--skip-git-repo-check',
         '--output-schema', 'schema.json', '--output-last-message', 'proposal.json', '-'],
        folder, input=prompt, timeout=600)
    return json.loads((folder / 'proposal.json').read_text())


def check(proposal, folder):
    for key, filename in [('module', 'analysis.py'), ('tests', 'test_analysis.py')]:
        source = proposal[key].strip() + '\n'
        if len(source) > 16000 or re.search(r'(?i)(sk-[a-z0-9_-]{18,}|github_pat_|ghp_|PRIVATE KEY)', source):
            raise ValueError('Unexpected content in proposed output')
        tree = ast.parse(source)
        if key == 'module' and not any(isinstance(n, ast.FunctionDef) and n.name == 'analyze' for n in tree.body):
            raise ValueError('Expected analyze()')
        (folder / filename).write_text(source)


def test_in_container(folder):
    # Expose only these public inputs, never the checkout, SSH agent, Docker socket or tokens.
    folder.chmod(0o755)
    for name in ('analysis.py', 'test_analysis.py', 'metrics.json'):
        path = folder / name
        if path.is_symlink():
            raise ValueError('Unexpected symlink in the proposal')
        if path.is_file():
            path.chmod(0o644)
    proc = run(['docker', 'run', '--rm', '--network=none', '--read-only', '--cap-drop=ALL',
                '--security-opt=no-new-privileges', '--memory=256m', '--cpus=1', '--pids-limit=48',
                '--user=65534:65534', '--mount', f'type=bind,src={folder},dst=/work,readonly',
                '--workdir=/work', 'python:3.12-slim', 'python', '-B', '-m', 'unittest', '-v',
                'test_analysis'], folder, capture_output=True)
    if not re.search(r'Ran [1-9][0-9]* tests? in ', proc.stderr) or not proc.stderr.strip().endswith('OK'):
        raise RuntimeError('Expected passing, nonempty tests')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--push', action='store_true', help='Use Codex once and push a tested feature branch')
    args = parser.parse_args()
    # Require the official upstream explicitly so forks cannot publish by accident.
    url = run(['git', 'remote', 'get-url', 'origin'], ROOT, capture_output=True).stdout.strip()
    if url not in {REPOSITORY, REPOSITORY[:-4], 'git@github.com:antonndang/churnscope-ml.git'}:
        raise SystemExit('Expected the ChurnScope origin. Check the repository first.')
    refs = run(['git', 'ls-remote', '--heads', 'origin'], ROOT, capture_output=True).stdout
    branches = {line.split('refs/heads/', 1)[1] for line in refs.splitlines()}
    with tempfile.TemporaryDirectory() as work:
        repo = Path(work) / 'checkout'
        run(['git', 'clone', '--quiet', '--branch', 'main', '--single-branch', '--depth', '1', url, str(repo)], ROOT)
        task = choose(json.loads((repo / 'automation/tasks.json').read_text()), branches, repo)
        if task is None:
            print('No pending tasks.')
            return
        slug, goal = task
        print(slug, goal)
        if not args.push:
            return
        run(['docker', 'image', 'inspect', 'python:3.12-slim'], ROOT, stdout=subprocess.DEVNULL)
        sandbox = Path(work) / 'proposal'
        sandbox.mkdir()
        (sandbox / 'metrics.json').write_bytes((repo / 'reports/metrics.json').read_bytes())
        check(generate(sandbox, goal), sandbox)
        (sandbox / 'proposal.json').unlink()
        (sandbox / 'schema.json').unlink()
        test_in_container(sandbox)
        target = repo / 'extensions' / slug
        target.mkdir(parents=True, exist_ok=False)
        for filename in ['analysis.py', 'test_analysis.py']:
            (target / filename).write_bytes((sandbox / filename).read_bytes())
        run(['git', 'add', '--', str(target.relative_to(repo))], repo)
        run(['git', 'diff', '--cached', '--check'], repo)
        run(['git', 'commit', '-m', 'feat: add ' + slug + ' analysis with tests'], repo)
        # Empty lease rejects concurrent branch creation, even if the new ref is an ancestor.
        ref = 'refs/heads/feature/' + slug
        run(['git', 'push', f'--force-with-lease={ref}:', 'origin', 'HEAD:' + ref], repo)


if __name__ == '__main__':
    main()
