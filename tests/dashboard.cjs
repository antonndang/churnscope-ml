// Exercise the embedded chart script with a minimal DOM, without browser dependencies.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync('reports/index.html', 'utf8');
const report = JSON.parse(fs.readFileSync('reports/metrics.json'));
const nodes = {};
for (const [, id] of html.matchAll(/id="([^"]+)"/g)) {
  nodes[id] = {setAttribute(k, v) { this[k] = v; }, addEventListener(k, fn) { this[k] = fn; }};
}
nodes.slider.value = '10';
const context = vm.createContext({document: {getElementById: id => nodes[id]}});
for (const [, code] of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) {
  vm.runInContext(code, context, {timeout: 2000});
}
for (const row of report.capacity) {
  nodes.slider.value = String(row.pct);
  nodes.slider.input();
  assert.equal(nodes.pct.textContent, row.pct + '%');
  assert.equal(nodes.precision.textContent, (100 * row.precision).toFixed(1) + '%');
  assert.equal(nodes.lift.textContent, row.lift.toFixed(2) + '×');
  assert.equal(nodes.dot.cx, 10 * row.pct);
  assert.ok(nodes.found.textContent.includes('finds ' + row.found + ' observed'));
}
console.log('Interactive capacity checks passed.');
