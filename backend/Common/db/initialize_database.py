import os
import re
from pathlib import Path

import bcrypt
import psycopg2
import yaml
from dotenv import load_dotenv
from psycopg2 import Error

from Common.shared_utils import DB_CONFIG, logger

load_dotenv()

SCHEMA_PATH = Path(__file__).parent / "schema.sql"
# The 98 species names that seed the `classes` table (ids = list index). Formerly the YOLO
# dataset yaml; moved here unchanged so the ids stay stable.
CLASSES_YAML = Path(__file__).parent / "species_classes.yaml"

# schema.sql type -> what Postgres' format_type() prints. Anything else passes through lowercased.
TYPE_NAMES = {
    "serial": "integer", "bigserial": "bigint", "int": "integer",
    "varchar": "character varying", "char": "character",
    "float": "double precision", "double": "double precision",
    "timestamp": "timestamp without time zone", "timestamptz": "timestamp with time zone",
    "bool": "boolean",
}
TABLE_CONSTRAINTS = ("UNIQUE", "PRIMARY", "FOREIGN", "CONSTRAINT", "CHECK")

LIVE_COLUMNS_SQL = """
    SELECT a.attname, format_type(a.atttypid, a.atttypmod)
    FROM pg_attribute a
    JOIN pg_class c ON c.oid = a.attrelid
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public' AND c.relkind = 'r' AND c.relname = %s
      AND a.attnum > 0 AND NOT a.attisdropped
"""


def get_db_connection(dbname="postgres"):
    try:
        return psycopg2.connect(**{**DB_CONFIG, "dbname": dbname})
    except Error as e:
        logger.error(f"Connection failed: {e}")
        return None


# --- schema.sql parsing ---------------------------------------------------------------------

def schema_statements():
    """Statements of schema.sql, comments stripped, file order."""
    sql = re.sub(r"--[^\n]*", "", SCHEMA_PATH.read_text())
    return [s.strip() for s in sql.split(";") if s.strip()]


def _split_top_level(body):
    """Split a CREATE TABLE body on commas that are not inside parentheses."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(body):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(body[start:i])
            start = i + 1
    parts.append(body[start:])
    return [" ".join(p.split()) for p in parts if p.strip()]


def parse_schema():
    """{table: [(column, type_text, definition)]} for every CREATE TABLE IF NOT EXISTS in schema.sql."""
    tables = {}
    for stmt in schema_statements():
        m = re.match(r"CREATE TABLE IF NOT EXISTS\s+(\w+)\s*\((.*)\)\s*$", stmt, re.S | re.I)
        if not m:
            continue
        columns = []
        for definition in _split_top_level(m.group(2)):
            if definition.upper().startswith(TABLE_CONSTRAINTS):
                continue
            name, type_text = definition.split()[:2]
            columns.append((name, type_text, definition))
        tables[m.group(1)] = columns
    return tables


def normalise_type(type_text):
    """'VARCHAR(255)' -> 'character varying(255)', 'INTEGER[]' -> 'integer[]'."""
    base, _, modifier = type_text.lower().partition("(")
    array = base.endswith("[]")
    base = base.removesuffix("[]")
    return TYPE_NAMES.get(base, base) + ("(" + modifier if modifier else "") + ("[]" if array else "")


# --- compare and update ----------------------------------------------------------------------

def schema_diff(cursor):
    """Compare schema.sql with the live DB. Returns (missing_tables, missing_columns, type_mismatches)."""
    missing_tables, missing_columns, type_mismatches = [], [], []
    for table, columns in parse_schema().items():
        cursor.execute(LIVE_COLUMNS_SQL, (table,))
        live = dict(cursor.fetchall())
        if not live:
            missing_tables.append(table)
            continue
        for name, type_text, definition in columns:
            if name not in live:
                missing_columns.append((table, definition))
            elif live[name] != normalise_type(type_text):
                type_mismatches.append(f"{table}.{name}: schema.sql {type_text}, database {live[name]}")
    return missing_tables, missing_columns, type_mismatches


def check_schema_match():
    """True iff no table or column is missing. Type mismatches are only warned about."""
    conn = get_db_connection(DB_CONFIG["dbname"])
    if not conn:
        return False
    conn.set_session(readonly=True)
    try:
        with conn.cursor() as cursor:
            missing_tables, missing_columns, type_mismatches = schema_diff(cursor)
    finally:
        conn.close()
    for mismatch in type_mismatches:
        logger.warning(f"Type mismatch, not applied automatically: {mismatch}")
    for table in missing_tables:
        logger.warning(f"Missing table: {table}")
    for table, definition in missing_columns:
        logger.warning(f"Missing column: {table}.{definition.split()[0]}")
    return not (missing_tables or missing_columns)


def _run(cursor, statement):
    """Run one statement inside a savepoint; on failure undo only that statement."""
    cursor.execute("SAVEPOINT stmt")
    try:
        cursor.execute(statement)
        cursor.execute("RELEASE SAVEPOINT stmt")
        return True
    except Error as e:
        cursor.execute("ROLLBACK TO SAVEPOINT stmt")
        logger.error(f"Failed: {' '.join(statement.split())[:120]} -> {str(e).strip()}")
        return False


def apply_schema_updates():
    """Create missing tables/indexes and add missing columns, in one transaction. Never drops anything."""
    conn = get_db_connection(DB_CONFIG["dbname"])
    if not conn:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("SET lock_timeout = '10s'")
        _, missing_columns, _ = schema_diff(cursor)
        failed = [s for s in schema_statements() if not _run(cursor, s)]
        for table, definition in missing_columns:
            _run(cursor, f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {definition}")
        for s in failed:  # e.g. an index on a column that was just added
            _run(cursor, s)
        missing_tables, missing_columns, _ = schema_diff(cursor)
        if missing_tables or missing_columns:
            conn.rollback()
            logger.error("Schema update incomplete, rolled back; database left untouched")
            return False
        conn.commit()
        logger.info("Schema updated")
        return True
    except Error as e:
        conn.rollback()
        logger.error(f"Schema update failed, rolled back: {e}")
        return False
    finally:
        conn.close()


# --- database, classes, admin ----------------------------------------------------------------

def database_exists():
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_CONFIG["dbname"],))
            return cursor.fetchone() is not None
    finally:
        conn.close()


def create_database():
    conn = get_db_connection()
    if not conn:
        return False
    try:
        conn.autocommit = True
        with conn.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE {DB_CONFIG['dbname']}")
        logger.info("Database created")
        return True
    except Error as e:
        logger.error(f"Error creating database: {e}")
        return False
    finally:
        conn.close()


def check_classes_populated():
    conn = None
    cursor = None
    try:
        conn = get_db_connection(DB_CONFIG["dbname"])
        if not conn:
            return False, 0, 0

        cursor = conn.cursor()

        with open(CLASSES_YAML, 'r', encoding='utf-8') as f:
            expected_count = len(yaml.safe_load(f).get('names', []))

        cursor.execute("SELECT COUNT(*) FROM classes")
        actual_count = cursor.fetchone()[0]
        return actual_count == expected_count, actual_count, expected_count

    except Exception as e:
        logger.error(f"Error checking classes: {e}")
        return False, 0, 0
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


def populate_classes(conn):
    cursor = None
    try:
        cursor = conn.cursor()

        with open(CLASSES_YAML, 'r', encoding='utf-8') as f:
            class_names = yaml.safe_load(f).get('names', [])

        if not class_names:
            logger.error("No classes found in YOLO config")
            return False

        for idx, name in enumerate(class_names):
            clean_name = name.encode('ascii', 'ignore').decode('ascii')
            cursor.execute(
                "INSERT INTO classes (id, name) VALUES (%s, %s) ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name",
                (idx, clean_name)
            )

        conn.commit()
        logger.info(f"Populated {len(class_names)} classes")
        return True

    except Exception as e:
        logger.error(f"Error populating classes: {e}")
        conn.rollback()
        return False
    finally:
        if cursor:
            cursor.close()


def seed_admin_account():
    """
    Creates a default admin account if CREATE_DEFAULT_ADMIN is enabled.
    Used primarily for reid_only deployment mode.
    """
    create_default_admin = os.getenv("CREATE_DEFAULT_ADMIN", "false").lower() == "true"

    if not create_default_admin:
        logger.info("CREATE_DEFAULT_ADMIN is disabled - skipping admin account creation")
        return True
    else:
        logger.info("Creating default admin account")

    conn = None
    cursor = None
    try:
        conn = get_db_connection(DB_CONFIG["dbname"])
        if not conn:
            logger.error("Failed to connect to database for admin seeding")
            return False

        cursor = conn.cursor()

        # Get admin credentials from env or use defaults
        admin_username = os.getenv("DEFAULT_ADMIN_USERNAME", "admin")
        admin_password = os.getenv("DEFAULT_ADMIN_PASSWORD", "admin")

        # Check if admin user already exists
        cursor.execute("SELECT id FROM users WHERE username = %s", (admin_username,))
        existing_admin = cursor.fetchone()

        if existing_admin:
            logger.info(f"Admin user '{admin_username}' already exists - skipping creation")
            return True

        # Create admin user with hashed password (same as existing signup logic)
        hashed_password = bcrypt.hashpw(admin_password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
        cursor.execute(
            """INSERT INTO users (username, password_hash, is_admin, is_guest)
               VALUES (%s, %s, %s, %s)""",
            (admin_username, hashed_password, True, False)
        )
        conn.commit()
        logger.info(f"Default admin account created: username='{admin_username}', password='{admin_password}'")
        return True

    except Exception as e:
        logger.error(f"Error creating default admin account: {e}")
        if conn:
            conn.rollback()
        return False
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


def initialize_database():
    """Make the DB match schema.sql additively. Returns False (server refuses to start) if it cannot."""
    try:
        exists = database_exists()
        if exists is None:
            return False
        if not exists and not create_database():
            return False

        if not check_schema_match():
            logger.warning("Schema out of date, applying additive updates (nothing is dropped)")
            apply_schema_updates()
            if not check_schema_match():
                logger.error("Schema still out of date, fix by hand (see DB_ALTERATION_AND_MIGRATION_ASSUMPTIONS.md)")
                return False
        logger.info("Schema validation completed successfully")

        classes_ok, actual, expected = check_classes_populated()
        if not classes_ok:
            logger.warning(f"Classes mismatch: found {actual}, expected {expected}; repopulating")
            conn = get_db_connection(DB_CONFIG["dbname"])
            if not conn:
                return False
            populate_classes(conn)
            conn.close()

        seed_admin_account()
        return True

    except Error as e:
        logger.error(f"Error initializing database: {e}")
        return False


if __name__ == "__main__":
    ok = initialize_database()
    logger.info("Database initialization completed successfully" if ok else "Database initialization failed")
    raise SystemExit(0 if ok else 1)
