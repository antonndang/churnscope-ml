"""Render a self-contained HTML dashboard using aggregate results only."""
import json
from html import escape


def comparison_table(report):
    if report is None:
        return ''
    base, more = report['original'], report['with_synthetic']
    rows = ''.join(
        f"<tr><td>{label}</td><td>{item['train_rows']:,}</td><td>{item['ap']:.4f}</td>"
        f"<td>{item['auc']:.4f}</td><td>{item['top_10']['found']}</td></tr>"
        for label, item in [('Original', base), ('With S4E1', more)])
    lo, hi = report['delta_ci95']['ap']
    return f"""<section><span>Kaggle Playground · Season 4, Episode 1</span>
    <h2>Did more training data help?</h2>
    <p>After overlap checks, {report['overlap_audit']['kept']:,} synthetic rows joined the training set.
    Both models were evaluated on the same {report['test_rows']:,} original test rows.</p>
    <div class="scroll"><table><thead><tr><th>Sample</th><th>Train rows</th><th>AP</th><th>ROC AUC</th>
    <th>Exits in top 10%</th></tr></thead><tbody>{rows}</tbody></table></div>
    <p>Change in average precision {report['delta']['ap']:+.4f} (paired 95% interval {lo:+.4f} to {hi:+.4f}).
    This comparison uses related synthetic data. It cannot establish performance on a new bank population.</p>
    </section>"""


def render(m, comparison=None):
    def row(items):
        return '<tr>' + ''.join(f'<td>{escape(str(v))}</td>' for v in items) + '</tr>'

    models = ''.join(row([k, f"{v['ap']:.3f}", f"{v['auc']:.3f}", f"{v['brier']:.3f}"])
                     for k, v in sorted(m['cv'].items(), key=lambda item: -item[1]['ap']))
    groups = ''.join(row([g['group'], g['n'], f"{g['recall']:.1%}", f"{g['fpr']:.1%}"])
                     for g in m['segments'])
    policies = ''.join(row([f"{p['threshold']:.3f}", p['tp'], p['fp'], p['fn'],
                            f"{p['precision']:.1%}", f"{p['recall']:.1%}", f"{p['f1']:.3f}"])
                       for p in (m['default'], m['point']))
    cards = ''
    for name, key in [('Average precision', 'ap'), ('ROC AUC', 'auc')]:
        low, high = m['ci95'][key]
        cards += f"""<div><span>{name}</span><b>{m['test'][key]:.3f}</b>
        <small>95% CI &nbsp; {low:.3f} – {high:.3f}</small></div>"""
    ranks = m['capacity']
    coords = ' '.join(f"{v['pct']*10},{220*(1-v['recall']):.3f}" for v in ranks)
    features = ''.join(f'<p class="bar">{escape(name)}<meter min="0" max="{max(0.01, max(m["ap_drop"].values()))}" value="{max(0,v)}"></meter>{v:.3f}</p>'
                       for name, v in list(m['ap_drop'].items())[:5])
    header = f"""<header><strong><i></i>ChurnScope</strong><span>Bank retention &nbsp; / &nbsp; Model report</span></header>
    <div class="intro"><div><span>Held-out results · {m['held_out']:,} customers</span>
    <h1>Who leaves the bank?</h1>
    <p>{escape(m['winner'])} &nbsp;·&nbsp; {m['test_exits']} observed exits &nbsp;·&nbsp;
    {m['test_exits']/m['held_out']:.1%} baseline exit rate</p></div><div class="cards">{cards}</div></div>"""
    body = f"""<section class="hero">
    <div class="control"><span>Review capacity</span><h2>Review the top <output id="pct">10%</output></h2>
    <input type="range" aria-label="Percentage of customers reviewed" min="5" max="50" step="5" value="10" id="slider">
    <div class="limits"><small>5%</small><small>50%</small></div>
    <p id="found" aria-live="polite"></p>
    <div class="stats"><div>Precision<b id="precision"></b></div><div>Recall<b id="recall"></b></div><div>Lift<b id="lift"></b></div></div></div>
    <div class="plot"><span>Share of all exits captured</span>
    <svg viewBox="-46 -14 568 263" role="img" aria-label="Cumulative share of observed exits captured as review capacity increases">
    <g stroke="#d4e4dd" stroke-width="1"><path d="M0 0H500M0 55H500M0 110H500M0 165H500M0 220H500"/></g>
    <g fill="#507067" font-size="12" text-anchor="end">
    <text x="-8" y="5">100%</text><text x="-8" y="60">75%</text><text x="-8" y="115">50%</text>
    <text x="-8" y="170">25%</text><text x="-8" y="224">0%</text></g>
    <g fill="#507067" font-size="12" text-anchor="middle">
    {''.join(f'<text x="{i*10}" y="241">{i}%</text>' for i in range(0,51,10))}</g>
    <polygon points="0,220 {coords} 500,220" fill="#bdebdc" opacity=".52"/>
    <path d="M0 220L500 110" stroke="#667e77" stroke-width="2.5" stroke-dasharray="6,5"/>
    <polyline points="0,220 {coords}" fill="none" stroke="#087761" stroke-width="4" stroke-linejoin="round"/>
    <line id="guide" x1="0" x2="0" y1="0" y2="220" stroke="#cc602d" stroke-dasharray="5,4"/>
    <circle id="dot" r="7" fill="#d96126" stroke="white" stroke-width="3"/></svg>
    <div class="legend">━ &nbsp;Ranked by score &nbsp; &nbsp; <em>┄ &nbsp;Random selection</em></div></div></section>
    <div class="grid"><section><span>Model selection · {m['development']:,} development rows</span>
    <h2>Five-fold comparison</h2>
    <table class="rank"><thead><tr><th>Model</th><th>AP ↑</th><th>AUC ↑</th><th>Brier ↓</th></tr></thead><tbody>{models}</tbody></table>
    <p>Winner selected by pooled out-of-fold average precision (AP).</p></section>
    <section><span>Permutation importance · test set</span><h2>Which inputs matter most?</h2>{features}
    <p>Mean drop in AP after shuffling one input eight times. This measures model reliance, not causation.</p></section></div>
    <section><span>Threshold analysis · test set</span><h2>How many exits do we miss?</h2>
    <div class="scroll"><table><thead><tr><th>Cutoff</th><th>Hits</th><th>False alerts</th><th>Misses</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
    <tbody>{policies}</tbody></table></div>
    <p>The second cutoff maximizes development F1. The slider above uses a separate fixed-capacity policy.</p></section>
    <section><span>Group audit · test set</span><h2>Where do error rates differ?</h2>
    <table><thead><tr><th>Group</th><th>Rows</th><th>Recall</th><th>False positive rate</th></tr></thead><tbody>{groups}</tbody></table>
    <p>Geography and gender are separate breakdowns at the tuned cutoff. Groups below 50 rows are omitted.</p></section>
    {comparison_table(comparison)}
    <footer>Educational retrospective study · 500 bootstrap resamples of fixed predictions · No estimate of preventable exits.</footer>
    <script>const points={json.dumps(ranks, allow_nan=False)};</script>"""
    return STYLE + header + body + SCRIPT


STYLE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ChurnScope | Bank retention</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f2;color:#102e29;font:16px/1.45 system-ui,sans-serif;margin:auto;
max-width:1170px;padding:0 26px 35px;font-variant-numeric:tabular-nums}header,.intro,.cards,.limits,.stats{
display:flex;justify-content:space-between;align-items:center}header{padding:22px 0;border-bottom:1px solid #ccd9d3}
strong{font-size:22px;letter-spacing:-1px}i{display:inline-block;width:17px;height:17px;border-radius:50%;
border:5px solid #008369;margin-right:9px}span{font-size:11px;text-transform:uppercase;font-weight:700;letter-spacing:1.5px;color:#537067}
.intro{margin:30px 0;gap:22px;flex-wrap:wrap}h1{font-size:clamp(31px,4vw,46px);line-height:1.12;letter-spacing:-1.9px;
margin:8px 0}p,footer,small{font-size:13px;color:#52675f;margin:12px 0 0}b{display:block;color:#087761;font-size:30px;line-height:1.35}
.cards{gap:28px}.cards>div{border-left:2px solid #c9ddd4;padding-left:17px}.cards small{font-size:12px}
section{background:white;border:1px solid #dce4de;border-radius:18px;margin-bottom:16px;padding:25px;min-width:0}
.hero,.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.hero{grid-template-columns:42% 1fr;padding:0;overflow:hidden;
background:#fafffc}.control{background:#103d36;color:white;padding:31px;display:flex;flex-direction:column;justify-content:center}
.control span,.control small,.stats{color:#b9dbce}.control h2{font-size:30px;margin-bottom:21px}
h2{font-size:22px;letter-spacing:-.7px;margin:6px 0 18px;line-height:1.25}output,.stats b{color:#89f1c9}
input{width:100%;accent-color:#83ebc6;cursor:pointer;margin:0}.limits small{margin:0}
.stats{border-top:1px solid #3d635a;padding-top:17px;font-size:13px}.stats b{font-size:25px}
#found{font-size:16px;margin:24px 0;color:white}.plot{padding:22px 28px 18px}.plot svg{display:block;width:100%;margin:10px 0}
.legend{text-align:center;color:#087761;font-size:13px;font-weight:600}em{color:#607b71;font-style:normal}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:right;border-bottom:1px solid #e6eee9;padding:9px 6px}
th{font-size:12px;color:#52675f}td:first-child,th:first-child{text-align:left}.rank tbody tr:first-child{background:#e1f6ed;color:#07644f;font-weight:650}
.scroll{overflow-x:auto}.bar{display:grid;grid-template-columns:130px 1fr 48px;align-items:center;gap:12px;margin:16px 0}
meter{width:100%;height:19px}meter::-webkit-meter-optimum-value{background:#0a856a}footer{text-align:center;margin:24px auto}
@media(max-width:820px){.hero,.grid{grid-template-columns:1fr}.hero{gap:0}body{padding:0 12px 20px}header span{display:none}
section,.control,.plot{padding:18px}td,th{padding:8px 3px;font-size:12px}.cards{gap:12px}.cards>div{padding-left:10px}
.cards b{font-size:25px}.bar{grid-template-columns:112px 1fr 38px;gap:8px}.stats b{font-size:21px}}
</style><body>"""

SCRIPT = """<script>
const el=id=>document.getElementById(id);
function update(){
  const p=points.find(v=>v.pct===Number(el('slider').value));
  el('pct').textContent=p.pct+'%';
  el('found').textContent='Reviewing '+p.reviewed.toLocaleString('en-US')+' customers finds '+p.found+' observed exits and '+(p.reviewed-p.found)+' false alerts.';
  for(const key of ['precision','recall']) el(key).textContent=(100*p[key]).toFixed(1)+'%';
  el('lift').textContent=p.lift.toFixed(2)+'×';
  const x=p.pct*10,y=220*(1-p.recall);
  el('dot').setAttribute('cx',x);el('dot').setAttribute('cy',y);
  el('guide').setAttribute('x1',x);el('guide').setAttribute('x2',x);el('guide').setAttribute('y1',y);
}
el('slider').addEventListener('input',update);update();
</script></body></html>"""
