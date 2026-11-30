#!/usr/bin/env bash
# Creates the database role and database the project expects. Run once.
#
# Usage:
#   SQLOPT_PASSWORD=change-me bash scripts/setup_postgres.sh
#
# By default it runs psql as the postgres OS user via sudo (standard on Ubuntu/Debian).
# If that does not fit your machine, set PG_ADMIN_PREFIX to the command that runs psql
# as a PostgreSQL superuser, for example PG_ADMIN_PREFIX="" with PGUSER/PGPASSWORD set.
set -euo pipefail
DB_USER="${SQLOPT_USER:-sqlopt}"
DB_NAME="${SQLOPT_DB:-sqlopt}"
DB_PASS="${SQLOPT_PASSWORD:?Set SQLOPT_PASSWORD first}"
ADMIN_PREFIX="${PG_ADMIN_PREFIX-sudo -u postgres}"

# shellcheck disable=SC2086
$ADMIN_PREFIX psql -v ON_ERROR_STOP=1 -q <<SQL
DO \$\$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '${DB_USER}') THEN
    CREATE ROLE ${DB_USER} LOGIN PASSWORD '${DB_PASS}';
  END IF;
END \$\$;
SELECT 'CREATE DATABASE ${DB_NAME} OWNER ${DB_USER}'
  WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '${DB_NAME}') \gexec
SQL
echo "Database '${DB_NAME}' with role '${DB_USER}' is ready."
