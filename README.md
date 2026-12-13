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
