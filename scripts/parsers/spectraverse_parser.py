"""
Spectraverse (.mgf) 格式解析器

Spectraverse是一个开源质谱数据库的去重和标准化预处理整合库(MGF格式)。
数据来源: 用户已下载的本地文件

MGF格式特点:
- BEGIN IONS / END IONS: 记录分隔符
- TITLE: 化合物ID (格式: SPECTRAVERSE0000000001)
- SOURCE: 来源数据库
- FORMULA: 分子式
- SMILES: 结构
- INCHI / INCHIKEY: 结构标识符
- IONMODE: 离子模式
- ADDUCT: 加合离子
- COMPOUND_NAME: 化合物名称
- NUM_PEAKS: 峰数量
- PRECURSOR_MZ: 母离子m/z
- PEPMASS: 母离子质量
- PARENT_MASS: 父离子质量
- MS_LEVEL: 质谱级别
- CHARGE: 电荷
- INSTRUMENT_TYPE: 仪器类型
- COLLISION_ENERGY_1 / COLLISION_ENERGY_2 / COLLISION_ENERGY_3: 碰撞能(eV)
- NORMALIZED_COLLISION_ENERGY_1 / NORMALIZED_COLLISION_ENERGY_2 / NORMALIZED_COLLISION_ENERGY_3: 归一化碰撞能(百分比)
- 峰列表: m/z intensity (空格分隔,每行一个峰)

碰撞能判断逻辑:
- 如果COLLISION_ENERGY_1是规整值(如35.0, 小数位数<=2)且NORMALIZED_COLLISION_ENERGY_1是不规整小数,
  说明原始碰撞能是CE -> is_nce=False
- 如果NORMALIZED_COLLISION_ENERGY_1是规整值且COLLISION_ENERGY_1是不规整小数,
  说明原始碰撞能是NCE -> is_nce=True
- 规整值判断: 数值的小数位数<=2
"""

import logging
import re
from typing import Iterator, Optional, Tuple, Generator
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .base_parser import BaseParser, MoleculeRecord, SpectrumRecord


def _is_whole_number(value: float, tolerance: float = 0.001) -> bool:
    """
    判断数值是否为规整值(整数或小数位数<=2)

    Args:
        value: 数值
        tolerance: 容差

    Returns:
        bool: True表示规整值
    """
    # 整数判断
    if abs(value - round(value)) < tolerance:
        return True
    # 小数位数<=2判断
    decimal_part = abs(value) - abs(int(value))
    decimal_str = f"{decimal_part:.10f}".rstrip('0')
    if '.' in decimal_str:
        decimal_digits = len(decimal_str.split('.')[1])
        return decimal_digits <= 2
    return True


class SpectraverseParser(BaseParser):
    """Spectraverse MGF格式解析器"""

    def __init__(self, file_path: str, skip_warnings: bool = True):
        """
        初始化解析器

        Args:
            file_path: MGF文件路径
            skip_warnings: 是否跳过RDKit警告的分子
        """
        self.file_path = file_path
        self.skip_warnings = skip_warnings
        self._record_count = 0
        self._skipped_no_smiles = 0
        self._skipped_no_peaks = 0
        self._skipped_invalid_mol = 0
        self._ce_is_original = 0  # CE为原始碰撞能
        self._nce_is_original = 0  # NCE为原始碰撞能

        if skip_warnings:
            rdkit_logger = logging.getLogger('rdkit')
            rdkit_logger.setLevel(logging.ERROR)

    def parse(self) -> Iterator[Tuple[SpectrumRecord, MoleculeRecord]]:
        """
        统一解析接口: yield (spectrum, molecule) 元组

        Yields:
            Tuple[SpectrumRecord, MoleculeRecord]
        """
        for spec, mol in self.parse_spectra_with_molecules():
            yield (spec, mol)

    def parse_spectra_with_molecules(self) -> Iterator[Tuple[SpectrumRecord, MoleculeRecord]]:
        """
        解析Spectraverse MGF文件 (流式读取, 生成器模式)

        跳过记录的条件:
        - 缺失SMILES
        - SMILES无法被RDKit解析
        - 无有效峰列表

        Yields:
            Tuple[SpectrumRecord, MoleculeRecord]
        """
        with open(self.file_path, 'r', encoding='utf-8', errors='replace') as f:
            for spec, mol in self._stream_parse(f):
                yield (spec, mol)

    def _stream_parse(self, f) -> Generator[Tuple[Optional[SpectrumRecord], Optional[MoleculeRecord]], None, None]:
        """
        流式解析MGF文件 - 逐行读取,不用将整个文件加载到内存

        Args:
            f: 已打开的文件对象

        Yields:
            Tuple[SpectrumRecord, MoleculeRecord]
        """
        current_record_lines = []

        for line in f:
            line = line.rstrip('\n\r')
            if line.strip() == 'BEGIN IONS':
                # 开始新记录
                current_record_lines = []
            elif line.strip() == 'END IONS':
                # 记录结束,解析
                if current_record_lines:
                    self._record_count += 1
                    spec, mol = self._parse_record('\n'.join(current_record_lines))
                    if spec is not None and mol is not None:
                        yield (spec, mol)
                current_record_lines = []
            else:
                # 收集记录内容
                if current_record_lines is not None:
                    current_record_lines.append(line)

    def _parse_record(self, rec: str) -> Tuple[Optional[SpectrumRecord], Optional[MoleculeRecord]]:
        """
        解析单条Spectraverse记录

        Args:
            rec: 记录文本

        Returns:
            Tuple[SpectrumRecord, MoleculeRecord] 或 (None, None)
        """
        try:
            lines = rec.strip().split('\n')
            if not lines:
                return (None, None)

            # 使用字典收集字段
            fields = {}
            peak_lines = []

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # 检查是否是峰数据行 (两个数值用空格分隔)
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        float(parts[0])
                        float(parts[1])
                        # 成功解析为数值,这是峰数据
                        peak_lines.append(line)
                        continue
                    except ValueError:
                        pass

                # 字段行 FIELD=VALUE
                if '=' in line:
                    idx = line.index('=')
                    field = line[:idx].strip()
                    value = line[idx+1:].strip()
                    fields[field.upper()] = value

            # 提取各字段
            title = fields.get('TITLE')
            smiles_raw = fields.get('SMILES')
            inchi_raw = fields.get('INCHI')
            inchikey_raw = fields.get('INCHIKEY')
            formula = fields.get('FORMULA')
            precursor_mz_str = fields.get('PRECURSOR_MZ')
            adduct = fields.get('ADDUCT')
            ms_level_str = fields.get('MS_LEVEL')
            ion_mode = fields.get('IONMODE')
            compound_name = fields.get('COMPOUND_NAME')
            # 碰撞能字段 - 注意是复数形式
            ce1_raw = fields.get('COLLISION_ENERGY_1')
            ce2_raw = fields.get('COLLISION_ENERGY_2')
            ce3_raw = fields.get('COLLISION_ENERGY_3')
            nce1_raw = fields.get('NORMALIZED_COLLISION_ENERGY_1')
            nce2_raw = fields.get('NORMALIZED_COLLISION_ENERGY_2')
            nce3_raw = fields.get('NORMALIZED_COLLISION_ENERGY_3')
            instrument = fields.get('INSTRUMENT_TYPE')

            # 跳过缺失SMILES的记录
            if not smiles_raw or smiles_raw.upper() in ('N/A', 'NA', '', 'NULL'):
                self._skipped_no_smiles += 1
                return (None, None)

            # 尝试解析SMILES
            mol = self._parse_smiles(smiles_raw)
            if mol is None:
                self._skipped_invalid_mol += 1
                return (None, None)

            # 标准化分子信息
            std_smiles = Chem.MolToSmiles(mol)
            std_inchi = fields.get('INCHI')  # 保留原始InChI
            if not std_inchi or std_inchi.upper() in ('N/A', 'NA', ''):
                std_inchi = Chem.MolToInchi(mol)
            std_inchikey = Chem.InchiToInchiKey(std_inchi) if std_inchi else None

            # 分离inchikey1和inchikey2
            if std_inchikey:
                parts = std_inchikey.split('-')
                inchikey1 = parts[0] if len(parts) > 0 else None
                inchikey2 = parts[1] if len(parts) > 1 else None
            elif inchikey_raw and inchikey_raw.upper() not in ('N/A', 'NA', ''):
                parts = inchikey_raw.split('-')
                inchikey1 = parts[0] if len(parts) > 0 else None
                inchikey2 = parts[1] if len(parts) > 1 else None
            else:
                inchikey1 = None
                inchikey2 = None

            # 计算单同位素质量
            mono_mass = rdMolDescriptors.CalcExactMolWt(mol)

            # 解析峰列表
            peaks = self._parse_peaks(peak_lines)
            if not peaks:
                self._skipped_no_peaks += 1
                return (None, None)

            # 解析碰撞能 - 判断原始类型
            collision_energy, is_nce = self._normalize_collision_energy_dual(
                ce1_raw, ce2_raw, ce3_raw,
                nce1_raw, nce2_raw, nce3_raw
            )

            # 解析离子模式
            ion_mode_normalized = None
            if ion_mode:
                ion_lower = ion_mode.lower()
                if 'positive' in ion_lower:
                    ion_mode_normalized = 'positive'
                elif 'negative' in ion_lower:
                    ion_mode_normalized = 'negative'

            # 解析质谱级别
            ms_level = 2
            if ms_level_str:
                try:
                    ms_level = int(ms_level_str.replace('MS', '').replace('MS', ''))
                except ValueError:
                    pass

            # 提取化合物ID (从TITLE字段: SPECTRAVERSE0000000001)
            original_id = None
            if title:
                original_id = title.strip()

            # 名称优先使用COMPOUND_NAME
            name = compound_name if compound_name else (title if title else None)

            # 创建分子记录
            molecule_record = MoleculeRecord(
                source='Spectraverse',
                original_id=original_id,
                inchi=std_inchi,
                smiles=std_smiles,
                inchikey1=inchikey1,
                inchikey2=inchikey2,
                name=name,
                formula=formula if formula else rdMolDescriptors.CalcMolFormula(mol),
                monoisotopic_mass=mono_mass
            )

            # 创建质谱记录
            spectrum_record = SpectrumRecord(
                source='Spectraverse',
                original_id=original_id,
                molecule_id=None,  # 将在入库时关联
                ms_level=ms_level,
                collision_energy=collision_energy,
                is_nce=is_nce,
                collision_energy_raw=f"CE={ce1_raw}, NCE={nce1_raw}",
                instrument_type=instrument,
                instrument=instrument,
                ion_mode=ion_mode_normalized,
                peaks_json=str(peaks),
                precursor_mz=float(precursor_mz_str) if precursor_mz_str else None,
                formula=formula,
                adduct=adduct,
                molecule_info=molecule_record
            )

            return (spectrum_record, molecule_record)

        except Exception as e:
            return (None, None)

    def _parse_smiles(self, smiles: str) -> Optional[Chem.Mol]:
        """
        解析SMILES字符串

        Args:
            smiles: SMILES字符串

        Returns:
            Chem.Mol 或 None
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            return mol
        except Exception:
            return None

    def _parse_peaks(self, peak_lines: list) -> list:
        """
        解析峰列表

        Args:
            peak_lines: 峰数据行列表

        Returns:
            List[List[float]]: [[m/z, intensity], ...]
        """
        peaks = []
        for line in peak_lines:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    mz = float(parts[0])
                    intensity = float(parts[1])
                    peaks.append([mz, intensity])
                except ValueError:
                    continue
        return peaks

    def _normalize_collision_energy_dual(
        self,
        ce1_raw: Optional[str] = None,
        ce2_raw: Optional[str] = None,
        ce3_raw: Optional[str] = None,
        nce1_raw: Optional[str] = None,
        nce2_raw: Optional[str] = None,
        nce3_raw: Optional[str] = None
    ) -> Tuple[Optional[float], bool]:
        """
        判断并标准化Spectraverse中的碰撞能

        使用第一个非nan的有效值

        判断逻辑:
        - 如果CE是规整值且NCE是不规整小数 -> CE是原始值
        - 如果NCE是规整值且CE是不规整小数 -> NCE是原始值
        - 如果两者都规整 -> 优先使用CE
        - 规整值: 整数或小数位数<=2

        Args:
            ce1_raw, ce2_raw, ce3_raw: CE原始字符串
            nce1_raw, nce2_raw, nce3_raw: NCE原始字符串

        Returns:
            Tuple[Optional[float], bool]: (碰撞能数值, is_nce标识)
        """
        def try_parse_float(s: Optional[str]) -> Optional[float]:
            if s is None:
                return None
            s = s.strip().lower()
            if s == 'nan' or s == 'n/a' or s == '':
                return None
            try:
                return float(s)
            except ValueError:
                return None

        # 收集所有CE和NCE值
        ce_values = [try_parse_float(ce1_raw), try_parse_float(ce2_raw), try_parse_float(ce3_raw)]
        nce_values = [try_parse_float(nce1_raw), try_parse_float(nce2_raw), try_parse_float(nce3_raw)]

        # 获取第一个非None的CE和NCE
        ce_value = None
        for v in ce_values:
            if v is not None:
                ce_value = v
                break

        nce_value = None
        for v in nce_values:
            if v is not None:
                nce_value = v
                break

        # 两种都无法解析
        if ce_value is None and nce_value is None:
            return (None, False)

        # 只有CE
        if ce_value is not None and nce_value is None:
            return (ce_value, False)

        # 只有NCE
        if ce_value is None and nce_value is not None:
            return (nce_value, True)

        # 两者都有
        ce_is_whole = _is_whole_number(ce_value)
        nce_is_whole = _is_whole_number(nce_value)

        # 情况1: CE规整, NCE不规整 -> CE是原始值
        if ce_is_whole and not nce_is_whole:
            self._ce_is_original += 1
            return (ce_value, False)

        # 情况2: NCE规整, CE不规整 -> NCE是原始值
        if nce_is_whole and not ce_is_whole:
            self._nce_is_original += 1
            return (nce_value, True)

        # 情况3: 两者都规整 -> 优先使用CE
        if ce_is_whole and nce_is_whole:
            self._ce_is_original += 1
            return (ce_value, False)

        # 情况4: 两者都不规整,使用CE
        self._ce_is_original += 1
        return (ce_value, False)

    def get_stats(self) -> dict:
        """获取解析统计信息"""
        return {
            'total_records': self._record_count,
            'skipped_no_smiles': self._skipped_no_smiles,
            'skipped_no_peaks': self._skipped_no_peaks,
            'skipped_invalid_mol': self._skipped_invalid_mol,
            'success_count': self._record_count - self._skipped_no_smiles - self._skipped_no_peaks - self._skipped_invalid_mol,
            'ce_is_original': self._ce_is_original,
            'nce_is_original': self._nce_is_original
        }