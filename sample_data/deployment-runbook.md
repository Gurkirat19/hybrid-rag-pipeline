# Deployment Runbook
## Release Process
Production deployments happen only on Tuesdays and Thursdays between 10 AM and 4 PM IST. Every deployment requires a passing CI pipeline, two code review approvals and a rollback plan. Friday deployments are prohibited except for SEV1 hotfixes approved by the engineering manager.
## Rollback
If error rate exceeds 2 percent for 10 minutes after deployment, roll back immediately using the previous stable release tag. Database migrations must be backward compatible so rollback never requires a database restore.
## Feature Flags
New features must ship behind a feature flag and be rolled out to 5 percent of users first, then 25 percent, then 100 percent over at least 24 hours.
