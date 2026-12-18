#!/usr/bin/env bash
# Budget alert on the billing account that pays for the project.
# Alerts at 50%, 80%, 100% of BUDGET_USD. It alerts; it does not stop spending.
set -euo pipefail
GCLOUD=${GCLOUD:-gcloud}
PROJECT=${PROJECT:-hpml-510801}
BUDGET_USD=${BUDGET_USD:-200}
ACCOUNT=$($GCLOUD billing projects describe "$PROJECT" --format='value(billingAccountName)' | sed 's|billingAccounts/||')
echo "Billing account: $ACCOUNT  project: $PROJECT  budget: \$$BUDGET_USD"
read -r -p "Create this budget alert? [y/N] " ok
[[ "$ok" == "y" ]] || exit 1
$GCLOUD services enable billingbudgets.googleapis.com --project "$PROJECT"
$GCLOUD billing budgets create --billing-account="$ACCOUNT" \
  --display-name="hpml-triage" --budget-amount="${BUDGET_USD}USD" \
  --filter-projects="projects/$PROJECT" \
  --threshold-rule=percent=0.5 --threshold-rule=percent=0.8 --threshold-rule=percent=1.0
