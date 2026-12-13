# Auto Site compiler and operator policies

A curated, deterministic TypeScript core from the private Auto Site Builder project. It contains evidence/media schemas, recipe eligibility and compilation, synthetic lead fixtures, same-origin return-path checks and preview-expiration policy. It creates structured preview documents; it does not deploy websites or send outreach.

## Run

Use Node.js 22.13 or newer:

```sh
npm ci
npm run check
npm run demo
```

The workspace lock retains the original exact Zod and TypeScript dependency versions and integrity records. The small test adapter uses that compiler to execute the original TypeScript modules. The recorded clean-copy check used already-installed, hash-pinned dependency files without network or a package installation; fresh npm installation was not tested.

The demo reports a ready synthetic metadata fixture, a blocked missing-media fixture, and blocked public promotion of private-only media. No image file is rendered, verified or licensed by this example. Its zero checksums, source markers, quality values and facts are explicitly synthetic test inputs; they are not evidence about a business or actual permission. Production callers must independently verify those inputs.

Checks cover a return path containing backslash/control characters, invalid expiration/clock values, revoked or unknown preview states, password verification, assigned media roles and rights, and quoted/duplicate-header CSV rejection. The importer intentionally supports simple unquoted CSV only. Callers still need the supplied schema and real source qualification before persistence.

The private operator app, customer/prospect media and records, database/session state, hosted infrastructure, browser QA and historical handoffs are outside this export. Their exclusion is not a full-source audit or runtime acceptance of that application. No original private data or history was modified. Full app/browser/Postgres deployment and live-source validation were not tested.

Original project code remains proprietary, matching the publication policy for source without an original open-source license. Existing third-party dependency notices remain intact. Public visibility grants no new license.
