import sqlite3
import os

# -----------------------------
# Base Directory
# -----------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

# -----------------------------
# Database Folder
# -----------------------------

DB_FOLDER = os.path.join(
    BASE_DIR,
    "database"
)

# Create folder if missing

os.makedirs(
    DB_FOLDER,
    exist_ok=True
)

# -----------------------------
# Database Path
# -----------------------------

DB_PATH = os.path.join(
    DB_FOLDER,
    "users.db"
)

# -----------------------------
# Connect Database
# -----------------------------

conn = sqlite3.connect(

    DB_PATH,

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

        email TEXT,

        password BLOB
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

# -----------------------------
# Commit Changes
# -----------------------------

conn.commit()