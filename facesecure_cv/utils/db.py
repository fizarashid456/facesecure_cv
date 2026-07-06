"""
Database utility for FaceSecure CV
Author: Fiza Rashid
"""

import psycopg2
from datetime import datetime

DB_CONFIG = {
    "host": "localhost",
    "database": "facesecure_db",
    "user": "postgres",
    "password": "your_password"
}

def get_connection():
    return psycopg2.connect(**DB_CONFIG)

def setup_db():
    """Create tables if not exists."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id SERIAL PRIMARY KEY,
            emotion VARCHAR(20) NOT NULL,
            confidence FLOAT NOT NULL,
            face_count INT DEFAULT 1,
            timestamp TIMESTAMP DEFAULT NOW()
        );
    """)
    conn.commit()
    cur.close(); conn.close()

def log_detection(emotion, confidence, face_count, timestamp):
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO detections (emotion, confidence, face_count, timestamp) VALUES (%s, %s, %s, %s)",
            (emotion, confidence, face_count, timestamp)
        )
        conn.commit()
        cur.close(); conn.close()
    except Exception as e:
        print(f"[DB] Logging error: {e}")

def get_stats():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT emotion, COUNT(*) as count, AVG(confidence) as avg_conf
        FROM detections GROUP BY emotion ORDER BY count DESC;
    """)
    rows = cur.fetchall()
    cur.close(); conn.close()
    return rows
