"""
MassSpecGym (.tsv) 格式解析器
来源: MassSpecGym 1.5 数据集 (231k+ spectra)

TSV格式特点:
- Tab分隔, 列包括: identifier, mzs, intensities, smiles, inchikey, formula,
  precursor_formula, parent_mass, precursor_mz, adduct, instrument_type,
  collision_energy, fold, simulation_challenge
- mzs和intensities为逗号分隔字符串
- SMILES直接提供
- InChIKey仅14字符 (inchikey1, 无part2)
- Adduct已标准化为 [M+X]+ 格式
- fold列: test → is_test=True; train/val → is_test=False
- simulation_challenge: True → is_virtual=True; False → 真实谱
"""

import csv
import json
import logging
from typing import Iterator, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .base_parser import BaseParser, MoleculeRecord, SpectrumRecord
from .spectrum_utils import normalize_and_filter_peaks


class MassSpecGymParser(BaseParser):
    """MassSpecGym TSV 格式解析器"""

    def __init__(self, file_path: str, skip_warnings: bool = True):
        """
        初始化解析器

        Args:
            file_path: TSV文件路径
            skip_warnings: 是否跳过RDKit警告的分子
        """
        self.file_path = file_path
        self.skip_warnings = skip_warnings
        self._record_count = 0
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
            reader = csv.DictReader(f, delimiter='\t')

            for row in reader:
                self._record_count += 1
                spec, mol = self._parse_row(row)
                if spec is not None and mol is not None:
                    yield (spec, mol)

    def _parse_row(self, row: dict) -> Tuple[Optional[SpectrumRecord], Optional[MoleculeRecord]]:
        """
        解析单行数据

        Returns:
            Tuple[SpectrumRecord, MoleculeRecord] 或 (None, None)
        """
        try:
            # === 解析分子信息 ===
            smiles_raw = row.get('smiles', '').strip()
            inchikey_raw = row.get('inchikey', '').strip()  # 仅14字符 inchikey1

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

            # 分离 inchikey1/inchikey2
            # TSV中的inchikey仅为14字符(inchikey1)，用RDKit重新计算完整InChIKey
            if std_inchikey:
                parts = std_inchikey.split('-')
                inchikey1 = parts[0] if len(parts) > 0 else None
                inchikey2 = parts[1] if len(parts) > 1 else None
            elif inchikey_raw:
                # fallback: 用原始inchikey1
                inchikey1 = inchikey_raw
                inchikey2 = None
            else:
                inchikey1 = None
                inchikey2 = None

            # 计算单同位素质量
            mono_mass = rdMolDescriptors.CalcExactMolWt(mol)

            # 分子式
            formula = rdMolDescriptors.CalcMolFormula(mol)

            # === 解析峰列表 ===
            mzs_str = row.get('mzs', '').strip()
            intensities_str = row.get('intensities', '').strip()

            if not mzs_str or not intensities_str:
                self._skipped_no_peaks += 1
                return (None, None)

            mz_list = [float(x) for x in mzs_str.split(',') if x]
            intensity_list = [float(x) for x in intensities_str.split(',') if x]

            if not mz_list or not intensity_list:
                self._skipped_no_peaks += 1
                return (None, None)

            # 归一化峰列表
            peaks = normalize_and_filter_peaks(mz_list, intensity_list)

            if not peaks:
                self._skipped_no_peaks += 1
                return (None, None)

            # === 其他字段 ===
            identifier = row.get('identifier', '').strip()
            precursor_mz_str = row.get('precursor_mz', '').strip()
            precursor_mz = float(precursor_mz_str) if precursor_mz_str else None
            adduct = row.get('adduct', '').strip() or None
            instrument_type = row.get('instrument_type', '').strip().lower() or None
            ce_str = row.get('collision_energy', '').strip()
            fold = row.get('fold', '').strip()
            simulation_challenge = row.get('simulation_challenge', '').strip()
            parent_mass_str = row.get('parent_mass', '').strip()

            # 碰撞能: 直接数值, 单位默认为eV
            collision_energy = float(ce_str) if ce_str else None

            # fold → is_test
            is_test = (fold == 'test')

            # simulation_challenge → is_virtual (入库时通过is_virtual字段)
            is_virtual = (simulation_challenge.lower() == 'true')

            # 创建分子记录
            molecule_record = MoleculeRecord(
                source='MassSpecGym',
                original_id=identifier,
                inchi=std_inchi,
                smiles=std_smiles,
                inchikey1=inchikey1,
                inchikey2=inchikey2,
                name=None,  # MassSpecGym无名称字段
                formula=formula,
                monoisotopic_mass=mono_mass
            )

            # 创建质谱记录
            spectrum_record = SpectrumRecord(
                source='MassSpecGym',
                original_id=identifier,
                molecule_id=None,
                ms_level=2,
                collision_energy=collision_energy,
                is_nce=False,
                collision_energy_raw=ce_str,
                instrument_type=instrument_type,
                instrument=None,
                ion_mode='positive',       # 均为正离子模式 ([M+H]+, [M+Na]+)
                peaks_json=json.dumps(peaks),
                precursor_mz=precursor_mz,
                formula=formula,
                adduct=adduct,
                is_test=is_test,
                is_commercial=False,
                is_virtual=is_virtual,
                molecule_info=molecule_record
            )

            return (spectrum_record, molecule_record)

        except Exception:
            return (None, None)

    def get_stats(self) -> dict:
        """获取解析统计信息"""
        success = (self._record_count - self._skipped_no_smiles
                   - self._skipped_invalid_mol - self._skipped_no_peaks)
        return {
            'total_records': self._record_count,
            'skipped_no_smiles': self._skipped_no_smiles,
            'skipped_invalid_mol': self._skipped_invalid_mol,
            'skipped_no_peaks': self._skipped_no_peaks,
            'success_count': success
        }
