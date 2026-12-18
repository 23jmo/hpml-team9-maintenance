#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
node scripts/records.mjs >/dev/null
node dashboard.mjs
node scripts/viewer.mjs
node scripts/tables.mjs

node scripts/contrasts.mjs >/dev/null
node scripts/disclosure.mjs
