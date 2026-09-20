"""
质谱入库脚本 (优化版)
功能:
1. 流式解析质谱数据 (生成器模式)
2. 批量入库 + 批量 commit
3. Inchikey 内存缓存 + 批量验证
4. 标记is_test和is_commercial

核心原则:
- 永远不要单独使用 INCHIKEY 进行去重或命中判断
- 查询数据库时：用 INCHIKEY 快速索引，用 INCHI 验证结构是否相同
- 批次内去重时：用 INCHI 精确去重

用法:
    python -m scripts.ingest.ingest_spectra --source MoNA --files data/raw/mona/*.msp --db data/database/specmol.db --molecule-not-found create --limit 5000
"""

import argparse
import logging
import sqlite3
import os
import sys
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.parsers.base_parser import BaseParser, MoleculeRecord, SpectrumRecord

# 配置日志
RDLogger.DisableLog('rdApp.*')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MoleculeNotFoundStrategy(Enum):
    """分子不存在时的处理策略"""
    SKIP = "skip"      # 跳过该质谱
    ERROR = "error"    # 报错并退出
    CREATE = "create"  # 直接创建分子记录


# 数据源配置
# Note: this release only ships the parsers listed here (Spectraverse for
# training, CASMI / MassSpecGym / InternalTest as external test sets).
SOURCE_CONFIG = {
    "CASMI": {"is_test": True, "is_commercial": False, "parser": "CASMIParser"},
    "Spectraverse": {"is_test": False, "is_commercial": False, "parser": "SpectraverseParser"},
    "InternalTest": {"is_test": False, "is_commercial": True, "parser": "InternalTestParser"},
    "MassSpecGym": {"is_test": False, "is_commercial": False, "parser": "MassSpecGymParser"},
}


def get_parser_class(source: str):
    """获取对应数据源的解析器类"""
    parser_map = {
        "CASMI": "scripts.parsers.casmi_parser.CASMIParser",
        "Spectraverse": "scripts.parsers.spectraverse_parser.SpectraverseParser",
        "InternalTest": "scripts.parsers.internal_test_parser.InternalTestParser",
        "MassSpecGym": "scripts.parsers.massspecgym_parser.MassSpecGymParser",
    }
    parser_path = parser_map.get(source)
    if not parser_path:
        raise ValueError(f"未知数据源: {source}")

    parts = parser_path.rsplit('.', 1)
    module = __import__(parts[0], fromlist=[parts[1]])
    return getattr(module, parts[1])


def verify_structure_match(
    inchi1: str,
    inchi2: str
) -> bool:
    """
    验证两个INCHI是否代表相同的分子(使用RDKit验证)

    Args:
        inchi1: 第一个inchi
        inchi2: 第二个inchi

    Returns:
        bool: True表示认为是同一个分子
    """
    try:
        mol1 = Chem.MolFromInchi(inchi1)
        mol2 = Chem.MolFromInchi(inchi2)
        if mol1 is None or mol2 is None:
            return False

        # 检查是否互为子结构（芳香体系处理后可能等价）
        if mol1.HasSubstructMatch(mol2) and mol2.HasSubstructMatch(mol1):
            return True

        return False
    except Exception:
        return False


def batch_insert_molecules(
    conn: sqlite3.Connection,
    mol_records: List[MoleculeRecord],
    source: str
) -> List[int]:
    """
    批量插入分子记录

    Returns:
        List[int]: 插入的分子ID列表
    """
    if not mol_records:
        return []

    cursor = conn.cursor()
    # 逐条插入并立即获取 lastrowid（SQLite 的 lastrowid 只返回最后一次插入的ID）
    mol_ids = []
    for mol in mol_records:
        cursor.execute(
            """
            INSERT INTO molecules (
                source, original_id, inchi, smiles,
                inchikey1, inchikey2, name, formula, monoisotopic_mass
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source,
                mol.original_id,
                mol.inchi,
                mol.smiles,
                mol.inchikey1,
                mol.inchikey2,
                mol.name,
                mol.formula,
                mol.monoisotopic_mass,
            )
        )
        mol_ids.append(cursor.lastrowid)
    conn.commit()
    return mol_ids


def find_molecules_by_inchikey(
    conn: sqlite3.Connection,
    inchikey1: str,
    inchikey2: str
) -> List[Tuple[int, str, str]]:
    """
    通过InChIKey查找已入库分子(返回id, inchi, smiles)

    Args:
        conn: 数据库连接
        inchikey1: InChIKey第一部分
        inchikey2: InChIKey第二部分

    Returns:
        List[Tuple[int, str, str]]: [(id, inchi, smiles), ...]
    """
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, inchi, smiles FROM molecules WHERE inchikey1 = ? AND inchikey2 = ?",
        (inchikey1, inchikey2)
    )
    return cursor.fetchall()


def batch_insert_spectra(
    conn: sqlite3.Connection,
    spectra_data: List[dict]
) -> int:
    """批量插入质谱记录"""
    if not spectra_data:
        return 0

    cursor = conn.cursor()
    cursor.executemany(
        """
        INSERT INTO spectra (
            molecule_id, source, original_id, ms_level,
            collision_energy, is_nce, instrument_type, instrument, ion_mode,
            peaks_json, precursor_mz, formula, adduct,
            is_test, is_commercial, is_virtual
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                s['molecule_id'],
                s['source'],
                s['original_id'],
                s['ms_level'],
                s['collision_energy'],
                1 if s['is_nce'] else 0,
                s['instrument_type'],
                s['instrument'],
                s['ion_mode'],
                s['peaks_json'],
                s['precursor_mz'],
                s['formula'],
                s['adduct'],
                1 if s['is_test'] else 0,
                1 if s['is_commercial'] else 0,
                1 if s.get('is_virtual', False) else 0,
            )
            for s in spectra_data
        ]
    )
    conn.commit()
    return len(spectra_data)


def ingest_spectra_streaming(
    source: str,
    file_paths: list,
    db_path: str = "data/database/specmol.db",
    molecule_not_found: str = "create",
    batch_size: int = 1000,
    limit: int = 0
):
    """
    批量入库质谱 (优化版)

    核心流程:
    1. 读取批次: 质谱和分子分别加入 buffer
    2. 批次内去重: 用 INCHI 精确去重（不用 INCHIKEY）
    3. 分类处理:
       - 未命中缓存的分子: 直接插入
       - 命中缓存的分子: 用 INCHIKEY 查数据库，用 INCHI 验证
    4. 建立 inchi -> molecule_id 映射
    5. 为质谱关联分子ID
    6. 批量插入质谱

    Args:
        source: 数据来源
        file_paths: 文件路径列表
        db_path: 数据库路径
        molecule_not_found: 分子不存在时的策略
        batch_size: 批量处理大小 (默认1000)
        limit: 限制入库记录数(0表示不限制)
    """
    config = SOURCE_CONFIG.get(source, {})
    config["source"] = source

    strategy = MoleculeNotFoundStrategy(molecule_not_found.lower())

    # 确保数据库目录存在
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)

    # 内存缓存: 已确认入库的inchikey对 (用于快速判断是否需要查库)
    verified_inchikeys: Set[Tuple[str, str]] = set()

    # 从数据库加载已存在的inchikey到缓存
    logger.info("加载已入库的inchikey到缓存...")
    cursor = conn.cursor()
    cursor.execute("SELECT inchikey1, inchikey2 FROM molecules")
    for row in cursor:
        if row[0] and row[1]:
            verified_inchikeys.add((row[0], row[1]))
    logger.info(f"缓存加载完成, 已入库 {len(verified_inchikeys)} 个分子")

    total_count = 0
    success_count = 0
    skip_count = 0
    error_count = 0

    # 批次缓冲区
    spectra_buffer: List[dict] = []
    molecules_in_batch: List[MoleculeRecord] = []

    # 获取解析器类
    parser_class = get_parser_class(source)

    def flush_batch():
        """清空批次缓冲区"""
        nonlocal success_count, verified_inchikeys

        if not spectra_buffer:
            return

        # ===== 步骤1: 批次内去重（用 INCHI 精确去重）=====
        inchi_to_representative: Dict[str, MoleculeRecord] = {}
        inchi_to_all_molecules: Dict[str, List[MoleculeRecord]] = {}

        for mol in molecules_in_batch:
            if not mol.inchi:
                # 无 INCHI，从 SMILES 重新生成
                try:
                    rdkit_mol = Chem.MolFromSmiles(mol.smiles)
                    if rdkit_mol:
                        mol.inchi = Chem.MolToInchi(rdkit_mol)
                except:
                    pass

            if not mol.inchi:
                # 仍然没有 INCHI，跳过
                continue

            if mol.inchi not in inchi_to_representative:
                inchi_to_representative[mol.inchi] = mol
                inchi_to_all_molecules[mol.inchi] = [mol]
            else:
                inchi_to_all_molecules[mol.inchi].append(mol)

        unique_molecules = list(inchi_to_representative.values())

        # ===== 步骤2: 分类处理 =====
        # inchi_to_molecule_id: INCHI -> 分子ID 的映射
        inchi_to_molecule_id: Dict[str, int] = {}

        # 2.1 未命中缓存的分子（用 INCHIKEY 判断）
        cache_miss: List[MoleculeRecord] = []
        cache_hit: Dict[Tuple[str, str], List[MoleculeRecord]] = {}

        for mol in unique_molecules:
            if not mol.inchikey1 or not mol.inchikey2:
                # 无效 INCHIKEY，跳过
                continue

            key = (mol.inchikey1, mol.inchikey2)
            if key not in verified_inchikeys:
                cache_miss.append(mol)
            else:
                if key not in cache_hit:
                    cache_hit[key] = []
                cache_hit[key].append(mol)

        # 2.2 插入未命中缓存的分子
        if cache_miss:
            mol_ids = batch_insert_molecules(conn, cache_miss, source)
            for mol, mol_id in zip(cache_miss, mol_ids):
                inchi_to_molecule_id[mol.inchi] = mol_id
                verified_inchikeys.add((mol.inchikey1, mol.inchikey2))

        # 2.3 验证命中缓存的分子
        for key, mols in cache_hit.items():
            existing = find_molecules_by_inchikey(conn, key[0], key[1])

            if not existing:
                # 缓存命中但数据库没有（边界情况），插入
                mol_ids = batch_insert_molecules(conn, mols, source)
                for mol, mol_id in zip(mols, mol_ids):
                    inchi_to_molecule_id[mol.inchi] = mol_id
            else:
                # 验证 INCHI 是否真的相同
                for mol in mols:
                    found = False
                    for db_id, db_inchi, db_smiles in existing:
                        if verify_structure_match(mol.inchi, db_inchi):
                            inchi_to_molecule_id[mol.inchi] = db_id
                            found = True
                            break

                    if not found:
                        # 哈希碰撞，插入新分子
                        mol_ids = batch_insert_molecules(conn, [mol], source)
                        inchi_to_molecule_id[mol.inchi] = mol_ids[0]
                        verified_inchikeys.add(key)

        # 2.4 为 molecules_in_batch 中不在 unique_molecules 中的实例填充映射
        # 同一 inchi 可能分散在不同的 inchikey 组中，验证成功后需要为所有实例填充
        for mol in molecules_in_batch:
            if mol.inchi and mol.inchi not in inchi_to_molecule_id:
                # 这个 inchi 不在映射中，尝试从 unique_molecules 中找
                for unique_mol in unique_molecules:
                    if unique_mol.inchi == mol.inchi and unique_mol.inchi in inchi_to_molecule_id:
                        inchi_to_molecule_id[mol.inchi] = inchi_to_molecule_id[unique_mol.inchi]
                        break

        # ===== 步骤3: 为质谱关联分子ID =====
        for spec in spectra_buffer:
            if spec.get('molecule_info') and spec['molecule_info'].inchi:
                spec['molecule_id'] = inchi_to_molecule_id.get(spec['molecule_info'].inchi)
            if spec['molecule_id'] is None:
                print(spec['molecule_info'].inchi, inchi_to_molecule_id.get(spec['molecule_info'].inchi), spec['molecule_info'])

        # ===== 步骤4: 批量插入质谱 =====
        batch_insert_spectra(conn, spectra_buffer)
        success_count += len(spectra_buffer)

        spectra_buffer.clear()
        molecules_in_batch.clear()

    for file_path in file_paths:
        logger.info(f"处理文件: {file_path}")
        parser = parser_class(file_path)

        for spec_record, mol_record in parser.parse():
            total_count += 1

            # 检查limit
            if limit > 0 and total_count > limit:
                flush_batch()
                logger.info(f"已达到限制数量: {limit}")
                break

            try:
                # 填充 molecule_info
                if spec_record and mol_record:
                    if not spec_record.molecule_info:
                        spec_record.molecule_info = mol_record

                # 准备质谱数据
                # 优先使用 record 的值, config 作为 fallback
                spec_data = {
                    'molecule_id': None,
                    'source': spec_record.source,
                    'original_id': spec_record.original_id,
                    'ms_level': spec_record.ms_level,
                    'collision_energy': spec_record.collision_energy,
                    'is_nce': spec_record.is_nce,
                    'instrument_type': spec_record.instrument_type,
                    'instrument': spec_record.instrument,
                    'ion_mode': spec_record.ion_mode,
                    'peaks_json': spec_record.peaks_json,
                    'precursor_mz': spec_record.precursor_mz,
                    'formula': spec_record.formula,
                    'adduct': spec_record.adduct,
                    'is_test': spec_record.is_test or config.get('is_test', False),
                    'is_commercial': spec_record.is_commercial or config.get('is_commercial', False),
                    'is_virtual': spec_record.is_virtual,
                    'molecule_info': spec_record.molecule_info,
                }
                spectra_buffer.append(spec_data)

                # 收集分子信息
                if mol_record:
                    molecules_in_batch.append(mol_record)

                # 达到批量处理阈值
                if len(spectra_buffer) >= batch_size:
                    flush_batch()

            except Exception as e:
                logger.error(f"  警告: 入库失败 ({e})")
                error_count += 1
                continue

            if total_count % 5000 == 0 and total_count > 0:
                logger.info(f"  进度: 已处理{total_count}条, 成功{success_count}条, 跳过{skip_count}条, 错误{error_count}条")

        if limit > 0 and total_count >= limit:
            break

        logger.info(f"  文件完成: 共处理{total_count}条")

    # 处理剩余的 buffer
    flush_batch()

    conn.close()
    logger.info(f"入库完成: 总计{total_count}条, 成功{success_count}条, 跳过{skip_count}条, 错误{error_count}条")


def main():
    parser = argparse.ArgumentParser(description="质谱入库脚本 (优化版)")
    parser.add_argument("--source", required=True,
                        choices=["MoNA", "MassBank", "GNPS", "NIST", "CASMI", "Spectraverse", "InternalTest", "MassSpecGym"],
                        help="数据来源")
    parser.add_argument("--files", required=True, nargs="+",
                        help="质谱数据文件路径")
    parser.add_argument("--db", default="data/database/specmol.db",
                        help="数据库路径")
    parser.add_argument("--molecule-not-found", default="create",
                        choices=["skip", "error", "create"],
                        help="分子不存在时的处理策略")
    parser.add_argument("--batch-size", type=int, default=1000,
                        help="批量处理大小 (默认1000)")
    parser.add_argument("--limit", type=int, default=0,
                        help="限制入库记录数(0表示不限制)")
    args = parser.parse_args()

    if len(args.files) == 1 and os.path.isdir(args.files[0]):
        files = [os.path.join(args.files[0], f) for f in os.listdir(args.files[0])]
    else:
        files = args.files
    ingest_spectra_streaming(
        args.source,
        files,
        args.db,
        args.molecule_not_found,
        args.batch_size,
        args.limit
    )


if __name__ == "__main__":
    main()
