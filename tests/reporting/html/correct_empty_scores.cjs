/** Checks what main.js shows when the page is filtered to one document (#915). */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const context = vm.createContext({ console, document: { addEventListener() {} }, window: { addEventListener() {} } });
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
context.input = JSON.parse(process.argv[3]);

// Arrays made in another context are never deepStrictEqual to ours, so compare JSON.
const shown = JSON.parse(vm.runInContext(`(() => {
    const data = extractDocumentMetrics({ doc_id: 'd1', comparison_result: input });
    const row = data.fieldAnalysis.table[0];
    const scores = [row.precision, row.recall, row.f1, ...Object.values(data.executiveSummary.metrics)];
    return JSON.stringify(scores.map(formatScore));
})()`, context));
assert.deepEqual(shown, JSON.parse(process.argv[4]));
