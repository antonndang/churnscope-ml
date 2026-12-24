"""Explore review capacity, error costs and group gaps from aggregate scores."""
import argparse
import json
from math import isfinite
from pathlib import Path


def minimum_capacity(report, recall):
    """Smallest measured budget that reaches the desired recall, if available."""
    if not 0 < recall <= 1:
        raise ValueError('Recall must be in (0, 1].')
    feasible = (r for r in report['capacity'] if r['recall'] >= recall)
    return min(feasible, key=lambda r: r['reviewed'], default=None)


def error_costs(report, false_alarm, missed_exit):
    """Compare two policies under user-supplied hypothetical error costs."""
    if not all(isfinite(c) and c >= 0 for c in (false_alarm, missed_exit)):
        raise ValueError('Error costs must be finite and nonnegative.')
    return {name: report[name]['fp'] * false_alarm + report[name]['fn'] * missed_exit
            for name in ('default', 'point')}


def fpr_gap(report, field):
    """Absolute range of false-positive rates within a single group definition."""
    groups = [s for s in report['segments'] if s['field'] == field and s['n'] > s['exits']]
    if len(groups) < 2:
        raise ValueError('Need at least two groups with observed non-exits.')
    low = min(groups, key=lambda g: g['fpr'])
    high = max(groups, key=lambda g: g['fpr'])
    return dict(high=high['group'], low=low['group'], gap=high['fpr'] - low['fpr'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--report', type=Path, default=Path('reports/metrics.json'))
    cli.add_argument('--recall', type=float, default=.60)
    cli.add_argument('--false-alarm', type=float, default=1.0)
    cli.add_argument('--missed-exit', type=float, default=3.0)
    cli.add_argument('--field', default='Geography')
    args = cli.parse_args()
    data = json.loads(args.report.read_text())
    try:
        budget = minimum_capacity(data, args.recall)
        costs = error_costs(data, args.false_alarm, args.missed_exit)
        gap = fpr_gap(data, args.field)
    except ValueError as error:
        cli.error(str(error))
    if budget:
        print(f"Smallest tested budget for {args.recall:.1%} recall: {budget['reviewed']} reviews "
              f"({budget['pct']}%), {budget['found']} observed exits.")
    else:
        print('No tested budget reaches the requested recall.')
    print(f"Hypothetical cost units: default {costs['default']:g}, tuned {costs['point']:g}.")
    print(f"False-positive gap for {args.field}: {100 * gap['gap']:.2f} percentage points "
          f"({gap['high']} vs {gap['low']}).")
