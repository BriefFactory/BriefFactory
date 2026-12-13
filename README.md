# BriefFactory

Cloud infrastructure on AWS and Azure, plus research software in Rust and Python.

## Cloud and DevOps projects

[Shortlist on Azure](https://github.com/BriefFactory/azure-shortlist) includes a Dockerized job tracker, an Azure DevOps pipeline and Terraform for three labs. The test logs show a release rollback, a private DNS failure and AKS scaling from three to six replicas.

[AWS sales pipeline](https://github.com/BriefFactory/aws-sales-pipeline) validates CSV files in Lambda before updating a report in S3. A malformed row triggered a CloudWatch alarm and left the last valid report intact.

[Margin on EC2](https://github.com/BriefFactory/margin-aws-infrastructure) shows how a voice tutor runs on Amazon Linux with encrypted EBS storage, Systems Manager access and a four-hour shutdown timer. The repository contains the deployment files.

## Research projects

[Market Replay](https://github.com/BriefFactory/market-replay) validates recorded
Kalshi and Coinbase order books and replays execution scenarios against visible
depth. The Rust codebase also includes a SQLite journal, account and order
simulators, a historical quote index, and a resumable backup verifier.

[Income Research Lab](https://github.com/BriefFactory/income-research-lab)
contains Python tools for chronological trade classification, constrained capital
allocation, and cash-flow simulation with settlement and withdrawals.

Both repositories include synthetic examples, tests, and setup instructions.
The project notes describe the measured workloads and the limits of each result.

[Brief Factory website](https://github.com/BriefFactory/brief-factory-site) contains the 15-page site, responsive navigation and offline form checks. Private business records and paid product files are excluded.

[Fair Price Research](https://github.com/BriefFactory/fair-price-research) contains an offline bar/strategy/accounting core with synthetic tests. [Solana history tools](https://github.com/BriefFactory/solana-history-tools) extracts checkpointed collection utilities from the private PumpSwap study; it does not contain trading rules or a profitable strategy.

## Sports and operations

- [College Basketball Desk](https://github.com/BriefFactory/college-basketball-desk): native game-line research UI, paper/mock receipts and synthetic verification.
- [NBA Research Core](https://github.com/BriefFactory/nba-research-core): four offline modules for market matching, quote eligibility and binary book depth; the private desktop app and trained models are excluded.
- [College Football Elo](https://github.com/BriefFactory/college-football-elo): portable probability/update functions and a chronological synthetic CSV example; not the private production service.
- [Master Control Center](https://github.com/BriefFactory/master-control-center): an Electron research-operations desk with a synthetic offline example and a disabled live bridge.

## Applications

- [Brief Factory for Atlassian](https://github.com/BriefFactory/brief-factory-codegeist): source-backed briefing tools for Forge, Jira, Confluence and Rovo.
- [Longtail due diligence](https://github.com/BriefFactory/longtail-dd-agent): explicit Solana token checks with source values and observation times.
- [Money Reset](https://github.com/BriefFactory/money-reset): browser debt-payoff and paycheck calculations.
- [Cloudbreak](https://github.com/BriefFactory/cloudbreak-aim): an offline aim/reaction game with a separate leaderboard display.
- [Lumen Pinball](https://github.com/BriefFactory/pinball): a static browser game with keyboard/touch controls and synthesized sound.
- [Sealed Calls](https://github.com/BriefFactory/sealed-calls), [Questboard](https://github.com/BriefFactory/questboard) and [Pixel Commons](https://github.com/BriefFactory/pixel-commons): forecasting, escrow and shared-state applications on the Gno testnet.
- [Anti-slop](https://github.com/BriefFactory/anti-slop): adapted review rules and a Python checker, with upstream attribution.

Work was developed with AI assistance. Research simulations, cloud labs and
testnet applications are identified in their repositories. They do not imply
verified trading income, production scale or independent security audits.

## Reviewed source packages

[Kalshi export observer](projects/kalshi-research) contains three read-only adapters and synthetic checks for local JSON status exports. It excludes the private strategy runners, desktop renderer and account connections. The package keeps its own licensing notice.

[NFL forecast research source](projects/nfl-research-source) includes forecasting/evaluation libraries and presentation source with30focused offline checks. Operational launchers are disabled; private datasets, fitted models, credentials and runtime records are excluded. This source export is separate from a fresh operational forecast or app delivery.

[Auto Site compiler](projects/auto-site-compiler) is an older-project core export with deterministic recipe/schema and operator-policy checks. It excludes the private operator UI, client facts, client media, database dumps and hosting state. It is separate from the recent-project résumé.

[Child-safety policy simulation](projects/child-safety-simulation) is an older-project offline extract for consent/timing rules, malformed credential handling and bounded PDF generation. It does not monitor children, detect emergencies or send messages; the private service is excluded. It is outside the recent-project résumé.

[Kalshi comparison display](projects/kalshi-perp-display) adds display normalization and checks for malformed nested candle/margin inputs. Its scope is display and input validation; the included research functions have no strategy, payoff, ledger, replay or GUI qualification.

[Kalshi token-bucket helper](projects/kalshi-rate-limit) adapts a rate limiter with finite-input and impossible-request guards, checked with a fake clock. The original MIT metadata and declared author are retained. Concurrency, fairness and live API adoption are not qualified by this check.
