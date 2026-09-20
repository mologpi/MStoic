"""
CASMI (.csv) 格式解析器
来源: CASMI2022 竞赛数据集整理的CSV

CASMI CSV格式特点:
- UTF-8编码
- 列包括: dataset, name, smiles, polarity, m/z, rt, adduct, level, ms2, files, link, instrument, ce_type, sample_type, ce, note
- SMILES直接提供
- MS2峰列表格式: "mz,intensity mz,intensity ..." (空格分隔)
- Collision energy格式: "35.0 eV"
- 所有数据标记为 is_test=True (测试集)

注意: CASMI2022全部~500项必须预留为测试集
"""

import csv
import logging
import re
from typing import Iterator, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .base_parser import BaseParser, MoleculeRecord, SpectrumRecord


class CASMIParser(BaseParser):
    """CASMI CSV 格式解析器"""

    def __init__(self, file_path: str, skip_warnings: bool = True):
        """
        初始化解析器

        Args:
            file_path: CASMI CSV文件路径
            skip_warnings: 是否跳过RDKit警告的分子
        """
        self.file_path = file_path
        self.skip_warnings = skip_warnings
        self._record_count = 0
        self._skipped_no_smiles = 0
        self._skipped_invalid_mol = 0
        self._skipped_no_peaks = 0
        self._skipped_no_ms2 = 0

        if skip_warnings:
            rdkit_logger = logging.getLogger('rdkit')
            rdkit_logger.setLevel(logging.ERROR)

    def parse(self) -> Iterator[Tuple[SpectrumRecord, MoleculeRecord]]:
        """
        统一解析接口: yield (spectrum, molecule) 元组

        Yields:
            Tuple[SpectrumRecord, MoleculeRecord]
        """
        with open(self.file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            headers = next(reader)

            # 找到各列索引
            idx = self._get_column_indices(headers)

            for row in reader:
                self._record_count += 1
                spec, mol = self._parse_row(row, idx)
                if spec is not None and mol is not None:
                    yield (spec, mol)

    def _get_column_indices(self, headers: list) -> dict:
        """获取各列的索引"""
        idx_map = {}
        for i, h in enumerate(headers):
            h_lower = h.lower()
            if h_lower == 'dataset':
                idx_map['dataset'] = i
            elif h_lower == 'name':
                idx_map['name'] = i
            elif h_lower == 'smiles':
                idx_map['smiles'] = i
            elif h_lower == 'polarity':
                idx_map['polarity'] = i
            elif h_lower == 'm/z' or h_lower == 'mz':
                idx_map['mz'] = i
            elif h_lower == 'rt':
                idx_map['rt'] = i
            elif h_lower == 'adduct':
                idx_map['adduct'] = i
            elif h_lower == 'level':
                idx_map['level'] = i
            elif h_lower == 'ms2':
                idx_map['ms2'] = i
            elif h_lower == 'files':
                idx_map['files'] = i
            elif h_lower == 'link':
                idx_map['link'] = i
            elif h_lower == 'instrument':
                idx_map['instrument'] = i
            elif h_lower == 'ce_type':
                idx_map['ce_type'] = i
            elif h_lower == 'sample_type':
                idx_map['sample_type'] = i
            elif h_lower == 'ce':
                idx_map['ce'] = i
            elif h_lower == 'note':
                idx_map['note'] = i

        return idx_map

    def _parse_row(self, row: list, idx: dict) -> Tuple[Optional[SpectrumRecord], Optional[MoleculeRecord]]:
        """
        解析单行数据

        Returns:
            Tuple[SpectrumRecord, MoleculeRecord] 或 (None, None)
        """
        try:
            # 提取SMILES
            smiles_raw = row[idx['smiles']].strip() if 'smiles' in idx else ''

            if not smiles_raw:
                self._skipped_no_smiles += 1
                return (None, None)

            # 解析SMILES
            mol = Chem.MolFromSmiles(smiles_raw)
            if mol is None:
                self._skipped_invalid_mol += 1
                return (None, None)

            # 标准化分子信息
            std_smiles = Chem.MolToSmiles(mol)
            std_inchi = Chem.MolToInchi(mol)
            std_inchikey = Chem.InchiToInchiKey(std_inchi) if std_inchi else None
            if std_inchi is None:
                self._skipped_invalid_mol += 1
                return (None, None)

            # 分离inchikey1和inchikey2
            if std_inchikey:
                parts = std_inchikey.split('-')
                inchikey1 = parts[0] if len(parts) > 0 else None
                inchikey2 = parts[1] if len(parts) > 1 else None
            else:
                inchikey1 = None
                inchikey2 = None

            # 计算单同位素质量
            mono_mass = rdMolDescriptors.CalcExactMolWt(mol)

            # 提取名称
            name = row[idx['name']].strip() if 'name' in idx else None

            # 提取分子式
            formula = rdMolDescriptors.CalcMolFormula(mol)

            # 解析MS2峰列表
            ms2_raw = row[idx['ms2']].strip() if 'ms2' in idx else ''
            peaks = self._parse_peaks(ms2_raw)

            if not peaks:
                self._skipped_no_peaks += 1
                return (None, None)

            # 解析precursor_mz
            mz_raw = row[idx['mz']].strip() if 'mz' in idx else ''
            precursor_mz = self._parse_float(mz_raw)

            # 解析adduct
            adduct = row[idx['adduct']].strip() if 'adduct' in idx else None

            # 解析碰撞能
            ce_raw = row[idx['ce']].strip() if 'ce' in idx else ''
            collision_energy, is_nce = self.normalize_collision_energy(ce_raw, precursor_mz, adduct)

            # 解析离子模式
            polarity_raw = row[idx['polarity']].strip() if 'polarity' in idx else ''
            ion_mode = 'positive' if polarity_raw == '+' else 'negative' if polarity_raw == '-' else None

            # 提取仪器信息
            instrument = row[idx['instrument']].strip() if 'instrument' in idx else None
            ce_type = row[idx['ce_type']].strip() if 'ce_type' in idx else None

            # 提取文件名
            files = row[idx['files']].strip() if 'files' in idx else None

            # 创建分子记录
            molecule_record = MoleculeRecord(
                source='CASMI',
                original_id=name,
                inchi=std_inchi,
                smiles=std_smiles,
                inchikey1=inchikey1,
                inchikey2=inchikey2,
                name=name,
                formula=formula,
                monoisotopic_mass=mono_mass
            )

            # 创建质谱记录
            spectrum_record = SpectrumRecord(
                source='CASMI',
                original_id=name,
                molecule_id=None,  # 将在入库时关联
                ms_level=2,  # CASMI MS2
                collision_energy=collision_energy,
                is_nce=is_nce,
                collision_energy_raw=ce_raw,
                instrument_type=None,
                instrument=instrument,
                ion_mode=ion_mode,
                peaks_json=str(peaks),  # 暂存为字符串
                precursor_mz=precursor_mz,
                formula=formula,
                adduct=adduct,
                is_test=True,  # CASMI全部为测试集
                molecule_info=molecule_record
            )

            return (spectrum_record, molecule_record)

        except Exception:
            return (None, None)

    def _parse_float(self, value: str) -> Optional[float]:
        """解析浮点数"""
        if not value:
            return None
        try:
            return float(value)
        except ValueError:
            return None

    def _parse_peaks(self, ms2_raw: str) -> list:
        """
        解析MS2峰列表

        CASMI格式: "mz1,intensity1 mz2,intensity2 ..." (空格分隔)

        Args:
            ms2_raw: MS2字段原始文本

        Returns:
            List[List[float]]: [[m/z, intensity], ...]
        """
        if not ms2_raw:
            return []

        peaks = []
        # 按空格分割
        pairs = ms2_raw.split()

        for pair in pairs:
            if not pair:
                continue
            # 按逗号分割 m/z,intensity
            parts = pair.split(',')
            if len(parts) >= 2:
                try:
                    mz = float(parts[0].strip())
                    intensity = float(parts[1].strip())
                    peaks.append([mz, intensity])
                except ValueError:
                    continue

        return peaks

    def get_stats(self) -> dict:
        """获取解析统计信息"""
        success = (self._record_count - self._skipped_no_smiles - self._skipped_invalid_mol
                   - self._skipped_no_peaks - self._skipped_no_ms2)
        return {
            'total_records': self._record_count,
            'skipped_no_smiles': self._skipped_no_smiles,
            'skipped_invalid_mol': self._skipped_invalid_mol,
            'skipped_no_peaks': self._skipped_no_peaks,
            'skipped_no_ms2': self._skipped_no_ms2,
            'success_count': success
        }