"""
为 internal_standerd_1.db 标记 is_test=True

逻辑：
  遍历 InternalTest 分子表，对每个分子的 inchikey1：
    1. 在训练库 (spectraverse-with-anchor.db) molecules 表中查找相同 inchikey1
    2. 如果未找到 → 分子不在训练集中 → is_test=True
    3. 如果找到 → 检查该分子在训练库中是否至少有一条 is_test=0 的质谱
       - 有 is_test=0 的质谱 → 分子在训练集中 → is_test=False
       - 全部质谱都是 is_test=1 → 分子仅在测试集中 → is_test=True

用法：
    python scripts/ingest/mark_internal_test.py \
        --internal-db data/database/internal_standerd_1.db \
        --reference-db data/database/spectraverse-with-anchor.db
"""

import argparse
import sqlite3
import sys
from pathlib import Path


def mark_internal_test(internal_db: str, reference_db: str, dry_run: bool = False):
    """
    根据训练库的 train/test 划分，标记 InternalTest 库中的 is_test。

    Args:
        internal_db: InternalTest 数据库路径
        reference_db: 训练库路径 (spectraverse-with-anchor.db)
        dry_run: 仅统计，不实际写入
    """
    conn_int = sqlite3.connect(internal_db)
    conn_ref = sqlite3.connect(reference_db)

    cur_int = conn_int.cursor()
    cur_ref = conn_ref.cursor()

    # 1. 获取 InternalTest 中每个分子的 inchikey1
    cur_int.execute("""
        SELECT id, inchikey1, inchikey2, name, formula
        FROM molecules
        WHERE source = 'InternalTest'
    """)
    internal_mols = cur_int.fetchall()
    print(f"InternalTest 分子总数: {len(internal_mols)}")

    # 2. 预加载: 训练库中所有 inchikey1 → 对应 molecule_id 列表
    cur_ref.execute("""
        SELECT m.id, m.inchikey1, m.inchikey2
        FROM molecules m
    """)
    ref_mols_all = cur_ref.fetchall()
    print(f"训练库分子总数: {len(ref_mols_all)}")

    # 构建 inchikey1 → [molecule_id, ...] 索引
    from collections import defaultdict
    ref_inchikey1_to_ids = defaultdict(list)
    for mol_id, ik1, ik2 in ref_mols_all:
        if ik1:
            ref_inchikey1_to_ids[ik1].append(mol_id)

    # 3. 预加载: 训练库中每个 molecule_id 是否在训练集中
    #    即是否至少有一条 is_test=0 的质谱
    cur_ref.execute("""
        SELECT molecule_id, MIN(is_test) as has_train
        FROM spectra
        WHERE ms_level = 2
        GROUP BY molecule_id
    """)
    # has_train=0 表示至少有一条 is_test=0 (训练) 质谱
    # has_train=1 表示所有质谱都是 is_test=1 (仅测试)
    mol_has_train = {}
    for mol_id, min_is_test in cur_ref.fetchall():
        mol_has_train[mol_id] = (min_is_test == 0)

    # 4. 判定每个 InternalTest 分子
    in_train_set = 0
    not_in_train_set = 0
    novel_molecules = 0      # inchikey1 在训练库中完全不存在
    test_only_molecules = 0  # inchikey1 存在但分子仅在测试集

    test_molecule_ids = []
    train_molecule_ids = []

    for mol_id, ik1, ik2, name, formula in internal_mols:
        is_test_mol = False
        reason = ""

        if not ik1:
            # 没有 inchikey1，保守标记为 test
            is_test_mol = True
            reason = "no_inchikey1"
            novel_molecules += 1
        elif ik1 not in ref_inchikey1_to_ids:
            # inchikey1 在训练库中完全不存在 → 新分子
            is_test_mol = True
            reason = "novel"
            novel_molecules += 1
        else:
            # inchikey1 存在 → 检查对应分子是否在训练集中
            ref_mol_ids = ref_inchikey1_to_ids[ik1]
            any_in_train = any(mol_has_train.get(rid, False) for rid in ref_mol_ids)

            if any_in_train:
                is_test_mol = False
                reason = "in_training"
                in_train_set += 1
            else:
                is_test_mol = True
                reason = "test_only"
                test_only_molecules += 1

        if is_test_mol:
            not_in_train_set += 1
            test_molecule_ids.append(mol_id)
        else:
            train_molecule_ids.append(mol_id)

    print(f"\n=== 判定结果 ===")
    print(f"新分子 (inchikey1 不在训练库中):          {novel_molecules}")
    print(f"测试集专属分子 (inchikey1 存在但仅测试):   {test_only_molecules}")
    print(f"在训练集中的分子:                          {in_train_set}")
    print(f"---")
    print(f"可标记 is_test=True 的分子:                {not_in_train_set}")
    print(f"应保持 is_test=False 的分子:               {in_train_set}")

    # 5. 获取这些分子对应的质谱数量
    if test_molecule_ids:
        placeholders = ','.join('?' * len(test_molecule_ids))
        cur_int.execute(f"""
            SELECT COUNT(*) FROM spectra
            WHERE molecule_id IN ({placeholders})
              AND source = 'InternalTest'
        """, test_molecule_ids)
        test_spectra_count = cur_int.fetchone()[0]
    else:
        test_spectra_count = 0

    if train_molecule_ids:
        placeholders = ','.join('?' * len(train_molecule_ids))
        cur_int.execute(f"""
            SELECT COUNT(*) FROM spectra
            WHERE molecule_id IN ({placeholders})
              AND source = 'InternalTest'
        """, train_molecule_ids)
        train_spectra_count = cur_int.fetchone()[0]
    else:
        train_spectra_count = 0

    print(f"\n可标记 is_test=True 的质谱数:              {test_spectra_count}")
    print(f"应保持 is_test=False 的质谱数:             {train_spectra_count}")

    # 显示在训练集中的分子详情
    if train_molecule_ids:
        print(f"\n=== 与训练集重叠的分子 (is_test=False) ===")
        placeholders = ','.join('?' * len(train_molecule_ids))
        cur_int.execute(f"""
            SELECT m.id, m.inchikey1, m.name, m.formula, COUNT(s.id) as n_spec
            FROM molecules m
            LEFT JOIN spectra s ON m.id = s.molecule_id AND s.source = 'InternalTest'
            WHERE m.id IN ({placeholders})
            GROUP BY m.id
            ORDER BY m.inchikey1
        """, train_molecule_ids)
        for row in cur_int.fetchall():
            print(f"  {row[1]} | {row[2][:50]} | {row[3]} | {row[4]} spectra")

    # 6. 执行更新
    if dry_run:
        print("\n[Dry-run] 未实际写入数据库。")
    else:
        if test_molecule_ids:
            placeholders = ','.join('?' * len(test_molecule_ids))
            cur_int.execute(f"""
                UPDATE spectra
                SET is_test = 1
                WHERE molecule_id IN ({placeholders})
                  AND source = 'InternalTest'
            """, test_molecule_ids)
            updated = cur_int.rowcount
            conn_int.commit()
            print(f"\n已更新 {updated} 条质谱的 is_test=True")
        else:
            print("\n没有需要标记为 is_test 的质谱。")

    conn_int.close()
    conn_ref.close()


def main():
    parser = argparse.ArgumentParser(
        description="为内部测试库标记 is_test，基于与训练库的分子重叠判断"
    )
    parser.add_argument(
        "--internal-db",
        default="data/database/internal_standerd_1.db",
        help="InternalTest 数据库路径"
    )
    parser.add_argument(
        "--reference-db",
        default="data/database/spectraverse-with-anchor.db",
        help="训练库路径"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅统计预览，不实际写入"
    )
    args = parser.parse_args()

    if not Path(args.internal_db).exists():
        print(f"错误: InternalTest 数据库不存在: {args.internal_db}")
        sys.exit(1)
    if not Path(args.reference_db).exists():
        print(f"错误: 训练库不存在: {args.reference_db}")
        sys.exit(1)

    mark_internal_test(args.internal_db, args.reference_db, args.dry_run)


if __name__ == "__main__":
    main()
