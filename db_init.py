"""SQLite schema initialization and default fastener catalog seeder."""

import os
import sqlite3

DEFAULT_PART_CATALOG = [
    (0, "合金内六角圆柱头螺栓", "合金钢", 1000),
    (1, "碳钢内六角圆柱头螺栓", "304不锈钢", 1000),
    (2, "十字槽沉头自攻螺钉", "45号钢", 1000),
    (3, "十字槽盘头机螺钉", "低碳钢", 1000),
    (4, "外六角螺栓", "中碳钢", 1000),
    (5, "螺母", "镀锌碳钢", 1000),
    (6, "盘头内六角螺栓", "碳钢", 1000),
    (7, "弹簧垫圈", "弹簧钢65Mn", 1000),
    (8, "台阶螺栓", "不锈钢", 1000),
    (9, "垫圈", "低碳钢", 1000),
]


def ensure_database(db_path: str, seed_defaults: bool = True) -> None:
    """Create database tables if missing and optionally seed the 10 default fastener classes."""
    conn = sqlite3.connect(db_path, timeout=10.0)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS parts_info
               (
                   cls_id INTEGER PRIMARY KEY,
                   part_name TEXT NOT NULL,
                   material TEXT,
                   stock INTEGER
               )"""
        )
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS untrained_parts_log
               (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   image_path TEXT,
                   capture_time TEXT
               )"""
        )
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS recognition_history
               (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   cls_id INTEGER,
                   confidence REAL,
                   capture_time TEXT,
                   orig_img_path TEXT,
                   feat_img_path TEXT
               )"""
        )
        if seed_defaults:
            cursor.execute("SELECT COUNT(*) FROM parts_info")
            if cursor.fetchone()[0] == 0:
                cursor.executemany(
                    "INSERT INTO parts_info (cls_id, part_name, material, stock) VALUES (?, ?, ?, ?)",
                    DEFAULT_PART_CATALOG,
                )
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    default_db = os.path.join(os.path.dirname(os.path.abspath(__file__)), "factory_data.db")
    ensure_database(default_db, seed_defaults=True)
    print(f"Initialized database: {default_db}")
