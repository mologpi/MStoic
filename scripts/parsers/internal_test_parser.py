"""
InternalTest (.csv) 格式解析器
来源: 自制实验测试数据集

CSV格式特点:
- 列包括: XICFile, index, compound_name, formula, adduct, charge, base_mass, ..., pick_ms2
- PubChem分子信息直接提供: pubchem_smiles, pubchem_inchi, pubchem_inchikey, pubchem_formula, pubchem_mass, pubchem_name
- pick_ms2 = JSON数组: [{"mz": precursor_mz, "rt": rt, "spectrum": {"mz":[...], "intensity":[...], "centroided":true}}]
- 均为Orbitrap正离子模式
- adduct格式需要标准化: +H → [M+H]+, +NH4 → [M+NH4]+, +Na → [M+Na]+, -C3H6+H → [M-C3H6+H]+
- 没有二级谱的可跳过
"""

import csv
import json
import logging
import re
from typing import Iterator, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .base_parser import BaseParser, MoleculeRecord, SpectrumRecord
from .spectrum_utils import normalize_and_filter_peaks


# Adduct normalization mapping: CSV adduct → standard [M+X]+ format
ADDUCT_NORMALIZE = {
    '+H':        '[M+H]+',
    '+NH4':      '[M+NH4]+',
    '+Na':       '[M+Na]+',
    '-C3H6+H':   '[M-C3H6+H]+',
}


class InternalTestParser(BaseParser):
    """InternalTest CSV 格式解析器"""

    def __init__(self, file_path: str, skip_warnings: bool = True):
        """
        初始化解析器

        Args:
            file_path: CSV文件路径
            skip_warnings: 是否跳过RDKit警告的分子
        """
        self.file_path = file_path
        self.skip_warnings = skip_warnings
        self._record_count = 0
        self._skipped_no_ms2 = 0
        self._skipped_no_smiles = 0
        self._skipped_invalid_mol = 0
        self._skipped_no_peaks = 0

        if skip_warnings:
            rdkit_logger = logging.getLogger('rdkit')
            rdkit_logger.setLevel(logging.ERROR)

    def parse(self) -> Iterator[Tuple[SpectrumRecord, MoleculeRecord]]:
        """
        统一解析接口: yield (spectrum, molecule) 元组

        Yields:
            Tuple[SpectrumRecord, MoleculeRecord]
        """
        csv.field_size_limit(10 * 1024 * 1024)

        with open(self.file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            headers = next(reader)

            # 找到各列索引
            idx = {}
            for i, h in enumerate(headers):
                h_lower = h.strip().lower()
                if h_lower == 'compound_name':
                    idx['compound_name'] = i
                elif h_lower == 'formula':
                    idx['formula'] = i
                elif h_lower == 'adduct':
                    idx['adduct'] = i
                elif h_lower == 'pick_rt':
                    idx['pick_rt'] = i
                elif h_lower == 'pick_ms2':
                    idx['pick_ms2'] = i
                elif h_lower == 'pubchem_name':
                    idx['pubchem_name'] = i
                elif h_lower == 'pubchem_mass':
                    idx['pubchem_mass'] = i
                elif h_lower == 'pubchem_formula':
                    idx['pubchem_formula'] = i
                elif h_lower == 'pubchem_smiles':
                    idx['pubchem_smiles'] = i
                elif h_lower == 'pubchem_inchi':
                    idx['pubchem_inchi'] = i
                elif h_lower == 'pubchem_inchikey':
                    idx['pubchem_inchikey'] = i

            for row in reader:
                self._record_count += 1
                spec, mol = self._parse_row(row, idx)
                if spec is not None and mol is not None:
                    yield (spec, mol)

    def _parse_row(self, row: list, idx: dict) -> Tuple[Optional[SpectrumRecord], Optional[MoleculeRecord]]:
        """
        解析单行数据

        Returns:
            Tuple[SpectrumRecord, MoleculeRecord] 或 (None, None)
        """
        try:
            # === 解析分子信息 ===

            smiles_raw = row[idx['pubchem_smiles']].strip() if 'pubchem_smiles' in idx else ''
            inchi_raw = row[idx['pubchem_inchi']].strip() if 'pubchem_inchi' in idx else ''
            inchikey_raw = row[idx['pubchem_inchikey']].strip() if 'pubchem_inchikey' in idx else ''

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
            if std_inchi is None:
                self._skipped_invalid_mol += 1
                return (None, None)

            std_inchikey = Chem.InchiToInchiKey(std_inchi)

            # 分离inchikey1和inchikey2
            if std_inchikey:
                parts = std_inchikey.split('-')
                inchikey1 = parts[0] if len(parts) > 0 else None
                inchikey2 = parts[1] if len(parts) > 1 else None
            elif inchikey_raw:
                parts = inchikey_raw.split('-')
                inchikey1 = parts[0] if len(parts) > 0 else None
                inchikey2 = parts[1] if len(parts) > 1 else None
            else:
                inchikey1 = None
                inchikey2 = None

            # 计算单同位素质量 (RDKit)
            mono_mass = rdMolDescriptors.CalcExactMolWt(mol)

            # 分子名称: 优先用pubchem_name
            name = row[idx['pubchem_name']].strip() if 'pubchem_name' in idx and row[idx['pubchem_name']].strip() else None
            compound_name = row[idx['compound_name']].strip() if 'compound_name' in idx else None

            # 分子式: 优先用RDKit计算的
            formula = rdMolDescriptors.CalcMolFormula(mol)
            if not formula:
                formula = row[idx['pubchem_formula']].strip() if 'pubchem_formula' in idx else None

            # === 解析MS2数据 ===
            ms2_raw = row[idx['pick_ms2']].strip() if 'pick_ms2' in idx else ''

            if not ms2_raw or ms2_raw == '[]':
                self._skipped_no_ms2 += 1
                return (None, None)

            ms2_data = json.loads(ms2_raw)
            if not ms2_data:
                self._skipped_no_ms2 += 1
                return (None, None)

            # 取第一个entry (当前数据每个record仅1个entry)
            entry = ms2_data[0]
            spectrum_data = entry.get('spectrum', {})
            mz_list = spectrum_data.get('mz', [])
            intensity_list = spectrum_data.get('intensity', [])

            if not mz_list or not intensity_list:
                self._skipped_no_peaks += 1
                return (None, None)

            # === 归一化峰列表 ===
            peaks = normalize_and_filter_peaks(mz_list, intensity_list)

            if not peaks:
                self._skipped_no_peaks += 1
                return (None, None)

            # === 解析precursor m/z ===
            precursor_mz = entry.get('mz', None)

            # === 解析adduct ===
            adduct_raw = row[idx['adduct']].strip() if 'adduct' in idx else None
            adduct = ADDUCT_NORMALIZE.get(adduct_raw, adduct_raw)

            # === 创建分子记录 ===
            molecule_record = MoleculeRecord(
                source='InternalTest',
                original_id=name or compound_name,
                inchi=std_inchi,
                smiles=std_smiles,
                inchikey1=inchikey1,
                inchikey2=inchikey2,
                name=name or compound_name,
                formula=formula,
                monoisotopic_mass=mono_mass
            )

            # === 创建质谱记录 ===
            spectrum_record = SpectrumRecord(
                source='InternalTest',
                original_id=name or compound_name,
                molecule_id=None,
                ms_level=2,
                collision_energy=None,           # 无碰撞能信息
                is_nce=False,
                collision_energy_raw=None,
                instrument_type='Orbitrap',
                instrument=None,
                ion_mode='positive',             # 均为正离子模式
                peaks_json=json.dumps(peaks),
                precursor_mz=precursor_mz,
                formula=formula,
                adduct=adduct,
                is_test=False,                   # 暂不标记为测试集
                is_commercial=True,              # 自制实验数据
                molecule_info=molecule_record
            )

            return (spectrum_record, molecule_record)

        except Exception:
            return (None, None)

    def get_stats(self) -> dict:
        """获取解析统计信息"""
        success = (self._record_count - self._skipped_no_smiles - self._skipped_invalid_mol
                   - self._skipped_no_ms2 - self._skipped_no_peaks)
        return {
            'total_records': self._record_count,
            'skipped_no_ms2': self._skipped_no_ms2,
            'skipped_no_smiles': self._skipped_no_smiles,
            'skipped_invalid_mol': self._skipped_invalid_mol,
            'skipped_no_peaks': self._skipped_no_peaks,
            'success_count': success
        }
