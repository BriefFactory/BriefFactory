const fs = require('node:fs');
const ts = require('typescript');
// Test/demo adapter only; use the pinned compiler instead of a second build tool.
require.extensions['.ts'] = (module, filename) => module._compile(ts.transpileModule(
  fs.readFileSync(filename, 'utf8'),
  {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}},
).outputText, filename);
