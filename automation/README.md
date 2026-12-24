# Optional local development queue

The scheduled GitHub Action is independent and requires no Codex credentials. This helper is for the owner of this repository. It is **off by default**. Enabling it sends the public task and aggregate report to Codex and consumes usage on your signed-in account.

1. Clone the repository on macOS or Linux. Set up Git push access, a global Git author, Python 3.12, Docker and the [Codex CLI](https://developers.openai.com/codex/cli/). Sign in to Codex with your ChatGPT account. Run `docker pull python:3.12-slim` once.
2. From the repository root run `python3 automation/propose.py` for a preview of the next task. No model call or push occurs in preview mode.
3. Run `python3 automation/propose.py --push` for one proposal. Review the resulting feature branch and open a pull request if useful. No changes go directly to main.
4. For an optional 8 AM local run, use `crontab -e` and add the lines below after adjusting paths. Use a machine set to Seattle time that is awake at 8 AM. Docker and Git credentials must work noninteractively. Remove the scheduled line to stop.

```cron
PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
0 8 * * * cd "$HOME/Projects/churnscope-ml" && python3 automation/propose.py --push >> "$HOME/churnscope-agent.log" 2>&1
```

Only tasks in [tasks.json](tasks.json) are eligible. Each proposal adds one standard-library analysis module and its tests to a new feature branch. The script skips branches that exist and extensions already in main. Once the queue is exhausted it makes no further Codex calls. If a proposal is rejected, remove its task before deleting its branch. A failed task remains pending, so pause cron to investigate repeated failures.

The helper starts from a clean public clone, checks the response format and runs generated tests in a read-only container with networking disabled. Generated tests can miss errors. Review the implementation and tests before merging. For usage and sandbox details see [Codex non-interactive mode](https://developers.openai.com/codex/noninteractive/).
