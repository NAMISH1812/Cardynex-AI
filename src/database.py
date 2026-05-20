import sqlite3

# -----------------------------
# Connect Database
# -----------------------------

conn = sqlite3.connect(
    "database/users.db",
    check_same_thread=False
)

cursor = conn.cursor()

# -----------------------------
# Users Table
# -----------------------------

cursor.execute(
    """
    CREATE TABLE IF NOT EXISTS users (

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        username TEXT UNIQUE,

        name TEXT,

        password TEXT
    )
    """
)

# -----------------------------
# Health Records Table
# -----------------------------

cursor.execute(
    """
    CREATE TABLE IF NOT EXISTS health_records (

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        username TEXT,

        timestamp TEXT,

        heart_rate REAL,

        blood_pressure REAL,

        cholesterol REAL,

        risk_probability REAL,

        recommendation TEXT
    )
    """
)

conn.commit()
# -----------------------------
# Alerts Table
# -----------------------------

cursor.execute(
    """
    CREATE TABLE IF NOT EXISTS alerts (

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        username TEXT,

        timestamp TEXT,

        severity TEXT,

        message TEXT
    )
    """
)

conn.commit()