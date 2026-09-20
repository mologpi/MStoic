"""
数据库初始化脚本
用法:
    python -m scripts.ingest.init_db --db data/database/specmol.db
"""

import argparse
import sqlite3
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def init_database(db_path: str):
    """
    初始化数据库,执行init_database.sql

    Args:
        db_path: 数据库路径
    """
    # 确保数据库目录存在
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    # 读取SQL脚本
    sql_script = project_root / "scripts" / "init_database.sql"
    with open(sql_script, 'r', encoding='utf-8') as f:
        sql_content = f.read()

    # 连接数据库并执行SQL
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print(f"初始化数据库: {db_path}")

    # 执行SQL脚本
    cursor.executescript(sql_content)

    conn.commit()

    # 验证表创建
    cursor.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table'
        ORDER BY name
    """)
    tables = [row[0] for row in cursor.fetchall()]
    print(f"已创建表: {', '.join(tables)}")

    # 验证视图创建
    cursor.execute("""
        SELECT name FROM sqlite_master
        WHERE type='view'
        ORDER BY name
    """)
    views = [row[0] for row in cursor.fetchall()]
    if views:
        print(f"已创建视图: {', '.join(views)}")

    # 验证触发器创建
    cursor.execute("""
        SELECT name FROM sqlite_master
        WHERE type='trigger'
        ORDER BY name
    """)
    triggers = [row[0] for row in cursor.fetchall()]
    if triggers:
        print(f"已创建触发器: {', '.join(triggers)}")

    conn.close()
    print("数据库初始化完成!")


def main():
    parser = argparse.ArgumentParser(description="数据库初始化脚本")
    parser.add_argument("--db", default="data/database/specmol.db",
                        help="数据库路径")
    args = parser.parse_args()

    init_database(args.db)


if __name__ == "__main__":
    main()