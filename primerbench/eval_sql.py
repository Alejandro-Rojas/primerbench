"""Synthetic SQLite result-based evaluation, without production connections."""
import re
import sqlite3
from contextlib import closing
from collections import Counter

SCHEMA = """clusters(id INTEGER, name TEXT, region TEXT)
queries(id INTEGER, cluster_id INTEGER, status TEXT, duration_ms INTEGER, user_name TEXT)"""
FIXTURES = [
    ([(1,"alpha","west"),(2,"beta","east"),(3,"gamma","west"),(4,"idle","east")],
     [(1,1,"FAILED",100,"ana"),(2,1,"FINISHED",200,"bob"),(3,2,"FAILED",400,"ana"),
      (4,2,"FINISHED",800,"bob"),(5,2,"FAILED",300,"ana"),(6,3,"FINISHED",50,"cy"),
      (7,1,"FINISHED",200,"ana"),(8,3,"FAILED",None,"cy")]),
    ([(1,"delta","east"),(2,"epsilon","west"),(3,"zeta","west"),(4,"empty","west")],
     [(1,1,"FINISHED",900,"lee"),(2,1,"FAILED",100,"lee"),(3,2,"FINISHED",50,"max"),
      (4,2,"FAILED",200,"lee"),(5,2,"FINISHED",300,"max"),(6,3,"FINISHED",200,"zoe"),
      (7,3,"FINISHED",None,"zoe"),(8,3,"FAILED",700,"max"),(9,3,"FAILED",300,"lee")]),
]
# A separate trusted query defines each result contract; two fixtures reduce
# the risk of passing with a hard-coded result or an accidentally equivalent query.
CASES = [
    ("Return all cluster names, sorted alphabetically.", "SELECT name FROM clusters ORDER BY name", True),
    ("Return the IDs of FAILED queries, sorted ascending.", "SELECT id FROM queries WHERE status='FAILED' ORDER BY id", True),
    ("Return the number of queries.", "SELECT COUNT(*) FROM queries", False),
    ("Return the number of FAILED queries.", "SELECT COUNT(*) FROM queries WHERE status='FAILED'", False),
    ("Return the total non-null duration_ms of FINISHED queries.", "SELECT SUM(duration_ms) FROM queries WHERE status='FINISHED'", False),
    ("Return the maximum non-null duration_ms.", "SELECT MAX(duration_ms) FROM queries", False),
    ("Return the number of distinct user names.", "SELECT COUNT(DISTINCT user_name) FROM queries", False),
    ("Return each status and its query count, ordered by status.", "SELECT status, COUNT(*) FROM queries GROUP BY status ORDER BY status", True),
    ("Return each user name and its query count, ordered by user name.", "SELECT user_name, COUNT(*) FROM queries GROUP BY user_name ORDER BY user_name", True),
    ("Return the IDs of queries with NULL duration_ms.", "SELECT id FROM queries WHERE duration_ms IS NULL", False),
    ("Return the names of all west-region clusters.", "SELECT name FROM clusters WHERE region='west'", False),
    ("Return each query ID and its cluster name, sorted by query ID.", "SELECT q.id,c.name FROM queries q JOIN clusters c ON q.cluster_id=c.id ORDER BY q.id", True),
    ("Return every cluster name and its query count, including zero, ordered by name.", "SELECT c.name,COUNT(q.id) FROM clusters c LEFT JOIN queries q ON c.id=q.cluster_id GROUP BY c.id,c.name ORDER BY c.name", True),
    ("Return every cluster name with no queries.", "SELECT c.name FROM clusters c WHERE NOT EXISTS(SELECT 1 FROM queries q WHERE q.cluster_id=c.id)", False),
    ("Return cluster names that have at least one FAILED query, without duplicates.", "SELECT DISTINCT c.name FROM clusters c JOIN queries q ON c.id=q.cluster_id WHERE q.status='FAILED'", False),
    ("Return the top two query IDs by duration_ms descending, excluding NULLs, breaking ties by ascending ID.", "SELECT id FROM queries WHERE duration_ms IS NOT NULL ORDER BY duration_ms DESC,id LIMIT 2", True),
    ("Return user names with at least two FAILED queries.", "SELECT user_name FROM queries WHERE status='FAILED' GROUP BY user_name HAVING COUNT(*)>=2", False),
    ("Return each region and its number of queries, ordered by region.", "SELECT c.region,COUNT(q.id) FROM clusters c LEFT JOIN queries q ON c.id=q.cluster_id GROUP BY c.region ORDER BY c.region", True),
    ("Return query IDs whose duration_ms exceeds the average non-null duration_ms.", "SELECT id FROM queries WHERE duration_ms>(SELECT AVG(duration_ms) FROM queries)", False),
    ("Return each query ID and its duration rank within its cluster, using descending duration_ms and DENSE_RANK, excluding NULL durations; order by query ID.", "SELECT id,DENSE_RANK() OVER(PARTITION BY cluster_id ORDER BY duration_ms DESC) FROM queries WHERE duration_ms IS NOT NULL ORDER BY id", True),
]
SQL_TASKS = [
    {"id": f"sql-{i:02}", "category": "sql",
     "prompt": "SQLite schema:\n" + SCHEMA + "\n" + question +
               "\nReturn only one read-only SELECT or WITH query, no Markdown. Return only the requested columns in the specified order.",
     "reference": reference, "ordered": ordered}
    for i,(question,reference,ordered) in enumerate(CASES,1)
]

ALLOWED_FUNCTIONS = {"count","sum","avg","min","max","total","coalesce","ifnull","nullif",
                     "abs","round","lower","upper","length","trim","like","dense_rank","rank",
                     "row_number","cast","typeof","substr","instr","iif"}
TABLES = {"clusters": {"id","name","region"}, "queries": {"id","cluster_id","status","duration_ms","user_name"}}


def authorizer(action, arg1, arg2, db, source):
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and arg1 in TABLES:
        # SQLite reports table-only reads (e.g. COUNT(*)) with db=None.
        if (db == "main" and arg2 in TABLES[arg1]) or (db in ("main", None) and arg2 == ""):
            return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute_sql(sql, fixture):
    if not isinstance(sql,str) or len(sql) > 12000 or not re.match(r"^\s*(SELECT|WITH)\b", sql, re.I):
        raise ValueError("not a bounded read-only query")
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript("CREATE TABLE clusters(id INTEGER PRIMARY KEY,name TEXT,region TEXT);"
                           "CREATE TABLE queries(id INTEGER PRIMARY KEY,cluster_id INTEGER,status TEXT,duration_ms INTEGER,user_name TEXT);")
        conn.executemany("INSERT INTO clusters VALUES(?,?,?)",fixture[0])
        conn.executemany("INSERT INTO queries VALUES(?,?,?,?,?)",fixture[1])
        conn.execute("PRAGMA query_only=ON")
        if hasattr(conn,"setlimit"):
            for limit,value in [(sqlite3.SQLITE_LIMIT_LENGTH,100000),(sqlite3.SQLITE_LIMIT_SQL_LENGTH,12000),
                                (sqlite3.SQLITE_LIMIT_COLUMN,32),(sqlite3.SQLITE_LIMIT_EXPR_DEPTH,40),
                                (sqlite3.SQLITE_LIMIT_COMPOUND_SELECT,12)]:
                conn.setlimit(limit,value)
        conn.set_authorizer(authorizer)
        # Bound VM instructions; recursive CTEs, writes, attachment, PRAGMAs,
        # extension loading, and unapproved functions are denied by authorizer.
        calls = 0
        def guard():
            nonlocal calls
            calls += 1
            return int(calls > 100)
        conn.set_progress_handler(guard,100)
        try:
            rows = conn.execute(sql).fetchmany(101)
        except sqlite3.Warning as exc:
            # Python 3.10 raises Warning for multiple SQL statements;
            # later versions raise ProgrammingError. Reject both safely.
            raise ValueError("SQL statement rejected") from exc
        if len(rows)>100:
            raise ValueError("too many rows")
        return rows


def row_key(row):
    # Require matching types and values; preserve duplicate rows.
    return tuple((type(value).__name__, value) for value in row)


def grade_sql(task, text):
    if not re.match(r"^\s*(SELECT|WITH)\b", text, re.I):
        return "format_error"
    for fixture in FIXTURES:
        expected = [row_key(row) for row in execute_sql(task["reference"],fixture)]
        try:
            actual = [row_key(row) for row in execute_sql(text,fixture)]
        except (sqlite3.Error,ValueError,OverflowError):
            return "sql_error"
        if task["ordered"]:
            if actual != expected:
                return "incorrect"
        elif Counter(actual) != Counter(expected):
            return "incorrect"
    return "pass"
