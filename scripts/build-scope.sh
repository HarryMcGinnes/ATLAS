#!/usr/bin/env bash
# Build the dashboards for one agency scope.
#
# Usage:   scripts/build-scope.sh <health|defence|ato|other_government>
# Local:   same command on a machine with the scope's master parquet in place.
#
# Scope status comes from config/scopes/<scope>.yaml. Draft scopes build nothing
# and exit 0, so nothing unverified is published.
set -euo pipefail

SCOPE="${1:?usage: build-scope.sh <scope>}"
CONFIG="config/scopes/${SCOPE}.yaml"
SITE_DIR="docs/${SCOPE}"
rm -rf "$SITE_DIR"

[ -f "$CONFIG" ] || { echo "No scope config: $CONFIG"; exit 1; }

STATUS=$(python3 -c "import yaml,sys; print(yaml.safe_load(open('$CONFIG'))['status'])")
if [ "$STATUS" != "live" ]; then
  echo "Scope '$SCOPE' is status '$STATUS': nothing built, nothing published."
  [ -n "${GITHUB_OUTPUT:-}" ] && echo "built=false" >> "$GITHUB_OUTPUT"
  exit 0
fi

case "$SCOPE" in
  health)
    MASTER="health/data/processed/master_health_contracts.parquet"
    mkdir -p "$SITE_DIR"
    python health/dashboards/HealthTAMOverview.py --input "$MASTER" \
      --output-dir "$SITE_DIR" --value-mode total --health-home "$SITE_DIR/index.html"
    python health/dashboards/HealthCompetitiveIntelligence.py --input "$MASTER" \
      --output-dir "$SITE_DIR" --value-mode total
    python health/dashboards/HealthContractExplorer.py --input "$MASTER" --output-dir "$SITE_DIR"
    python health/dashboards/HealthAgencyIntelligence.py --input "$MASTER" --output-dir "$SITE_DIR"
    ;;
  defence)
    MASTER="defence/data/processed/master_defence_contracts.parquet"
    mkdir -p "$SITE_DIR"
    python defence/dashboards/DefenceTAM.py --input "$MASTER" --output-dir "$SITE_DIR" --value-mode total
    python defence/dashboards/CompetitiveIntelligence.py --input "$MASTER" --output-dir "$SITE_DIR"
    python defence/dashboards/ContractExplorer.py --input "$MASTER" --output-dir "$SITE_DIR" --value-mode total
    python defence/dashboards/ServiceOfferingGrowth.py --input "$MASTER" --output-dir "$SITE_DIR" --value-mode total
    python3 scripts/build-defence-index.py "$SITE_DIR"
    python3 scripts/apply-nav.py "$SITE_DIR" defence "Dashboard last refreshed: $(TZ=Australia/Sydney date '+%d %b %Y %H:%M %Z')"
    mkdir -p audits/austender/defence_published
    mv docs/defence/*.csv audits/austender/defence_published/ 2>/dev/null || true
    ;;
  *)
    echo "Scope '$SCOPE' is marked live but has no build defined. Add it to build-scope.sh."
    exit 1
    ;;
esac

[ -n "${GITHUB_OUTPUT:-}" ] && echo "built=true" >> "$GITHUB_OUTPUT"
echo "Built scope '$SCOPE' into $SITE_DIR"
