"""Central configuration: database connection, planner switches, hint sets."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DBConfig:
    host: str = os.getenv("SQLOPT_HOST", "localhost")
    port: int = int(os.getenv("SQLOPT_PORT", "5432"))
    dbname: str = os.getenv("SQLOPT_DB", "sqlopt")
    user: str = os.getenv("SQLOPT_USER", "sqlopt")
    password: str = os.getenv("SQLOPT_PASSWORD", "")


# Only these planner switches may be toggled. Never build SET statements from user input.
ALLOWED_GUCS = frozenset({
    "enable_hashjoin", "enable_mergejoin", "enable_nestloop",
    "enable_seqscan", "enable_indexscan", "enable_indexonlyscan", "enable_bitmapscan",
})

# Candidate plans are produced by switching planner methods on and off (Bao-style hint sets).
# Index 0 MUST stay the PostgreSQL default (no overrides); the optimizer relies on it.
HINT_NAMES = [
    "default",
    "no hash join",
    "no merge join",
    "no nested loop",
    "no index scans",
    "no sequential scans",
    "hash join only",
    "nested loop only",
]
HINT_SETS = [
    {},
    {"enable_hashjoin": "off"},
    {"enable_mergejoin": "off"},
    {"enable_nestloop": "off"},
    {"enable_indexscan": "off", "enable_indexonlyscan": "off", "enable_bitmapscan": "off"},
    {"enable_seqscan": "off"},
    {"enable_nestloop": "off", "enable_mergejoin": "off"},
    {"enable_hashjoin": "off", "enable_mergejoin": "off"},
]

DEFAULT_TIMEOUT_MS = 20_000     # per-execution cap during collection and evaluation
TIMEOUT_PENALTY_FACTOR = 2.0    # a timed-out run is recorded as 2x the timeout
DEFAULT_REPEAT = 3              # executions per (query, hint set); median is kept

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
