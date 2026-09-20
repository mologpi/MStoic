"""
数据格式解析器基类
定义统一的解析接口，供各数据库解析器继承实现

设计原则:
1. 生成器模式: 逐条yield而非一次性返回列表,便于处理大规模数据
2. 统一返回: parse()方法返回(spectrum, molecule)元组,便于入库逻辑统一处理
3. 质谱入库时即完成分子关联: 不需要单独的link步骤
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Iterator, List, Tuple, Any


@dataclass
class MoleculeRecord:
    """化合物记录"""
    source: str                      # 数据来源: 'PubChem', 'CASMI-only'
    original_id: str                 # 原始数据库ID
    inchi: Optional[str] = None
    smiles: Optional[str] = None
    inchikey1: Optional[str] = None   # InChIKey第一部分(14字符,二维结构哈希)
    inchikey2: Optional[str] = None   # InChIKey第二部分(10字符,手性哈希)
    name: Optional[str] = None
    formula: Optional[str] = None
    monoisotopic_mass: Optional[float] = None


@dataclass
class SpectrumRecord:
    """质谱记录"""
    source: str                      # 数据来源: 'MoNA', 'MassBank', 'GNPS', 'NIST', 'CASMI'
    original_id: str                  # 原始数据库ID
    molecule_id: Optional[int] = None # 关联的分子ID(入库后填充)
    ms_level: int = 2                # 1 or 2
    collision_energy: Optional[float] = None  # 碰撞能数值 (eV或NCE百分比,取决于is_nce)
    is_nce: bool = False             # False=collision_energy单位为eV, True=collision_energy单位为NCE百分比(0-100)
    collision_energy_raw: Optional[str] = None # 原始字符串(待解析)
    instrument_type: Optional[str] = None
    instrument: Optional[str] = None
    ion_mode: Optional[str] = None   # 'positive', 'negative'
    peaks_json: str = "[]"           # [[m/z, intensity], ...]
    precursor_mz: Optional[float] = None
    formula: Optional[str] = None
    adduct: Optional[str] = None
    is_test: bool = False            # 是否为测试集
    is_commercial: bool = False      # 是否商业数据
    is_virtual: bool = False         # 是否为虚拟谱(模拟/预测生成)

    # 关联的分子信息(用于入库时查找/创建分子)
    # 如果解析时能同时获取分子信息,则填充此字段
    molecule_info: Optional[MoleculeRecord] = None


# 解析结果类型: (质谱记录, 分子记录) 或 (None, 分子记录)
ParseResult = Tuple[Optional[SpectrumRecord], Optional[MoleculeRecord]]


class BaseParser(ABC):
    """数据格式解析器基类"""

    def parse(self) -> Iterator[ParseResult]:
        """
        统一解析接口,逐条yield (spectrum, molecule) 元组

        对于质谱数据库: yield (SpectrumRecord, MoleculeRecord)
        对于化合物库(如PubChem): yield (None, MoleculeRecord)

        子类应优先重写此方法,或重写_parse_spectra/_parse_molecules

        Yields:
            ParseResult: (spectrum_record, molecule_record) 元组
        """
        # 默认实现: 分别遍历spectra和molecules
        # 子类可优化为单次遍历同时产出两者
        for mol in self.parse_molecules():
            yield (None, mol)
        for spec, mol in self.parse_spectra_with_molecules():
            yield (spec, mol)

    def parse_molecules(self) -> Iterator[MoleculeRecord]:
        """
        解析化合物记录(生成器模式)

        Yields:
            MoleculeRecord: 化合物记录
        """
        # 默认空实现,子类根据需要重写
        return
        yield  # 使其成为生成器

    def parse_spectra(self) -> Iterator[SpectrumRecord]:
        """
        解析质谱记录(生成器模式)

        Yields:
            SpectrumRecord: 质谱记录
        """
        # 默认空实现,子类根据需要重写
        return
        yield  # 使其成为生成器

    def parse_spectra_with_molecules(self) -> Iterator[Tuple[SpectrumRecord, MoleculeRecord]]:
        """
        解析质谱及其关联的分子(生成器模式)

        默认实现: 先按文件名解析spectra,再尝试从同文件/关联文件获取分子信息
        子类可重写以优化为单次遍历

        Yields:
            Tuple[SpectrumRecord, MoleculeRecord]: (质谱记录, 关联分子记录)
        """
        # 默认空实现,子类根据需要重写
        return
        yield  # 使其成为生成器

    def compute_inchikey(self, smiles: Optional[str] = None, inchi: Optional[str] = None) -> tuple:
        """
        计算InChIKey (由RDKit实现)

        Args:
            smiles: SMILES字符串
            inchi: InChI字符串

        Returns:
            tuple: (inchikey1, inchikey2) 或 (None, None)
        """
        # TODO: 使用RDKit计算InChIKey
        # from rdkit import Chem
        # mol = Chem.MolFromSmiles(smiles) if smiles else Chem.MolFromInchi(inchi)
        # if mol is None:
        #     return (None, None)
        # inchikey = Chem.MolToInchiKey(mol)
        # return (inchikey[:14], inchikey[15:])
        raise NotImplementedError("待RDKit集成后实现")

    def validate_and_normalize_smiles(self, smiles: str) -> Optional[str]:
        """
        验证并标准化SMILES (由RDKit实现)

        Args:
            smiles: 原始SMILES

        Returns:
            str: 标准化后的SMILES，或None(如果无效)
        """
        # TODO: 使用RDKit验证和标准化
        raise NotImplementedError("待RDKit集成后实现")

    @staticmethod
    def normalize_collision_energy(
        raw: str,
        precursor_mz: Optional[float] = None,
        adduct: Optional[str] = None
    ) -> Tuple[Optional[float], bool]:
        """
        标准化碰撞能字符串

        返回 (碰撞能数值, is_nce) 元组:
        - is_nce=False: collision_energy单位为eV
        - is_nce=True: collision_energy单位为NCE百分比(0-100)

        注意: 不再将NCE转换为CE/eV,保留原始值和类型标识

        已知格式:
        - 纯数字: "35" -> (35.0, False) 作为eV
        - 数字+单位: "35 eV", "35eV", "35ev" -> (35.0, False) 作为eV
        - NCE格式: "NCE 20%", "20% NCE", "20(NCE)", "20% (nominal)" -> (20.0, True) 作为NCE百分比
        - 范围格式: "20-40 eV", "20~40 eV" -> (30.0, False) eV取均值
        - NCE范围格式: "20-40%" -> (30.0, True) NCE百分比取均值

        Args:
            raw: 原始碰撞能字符串
            precursor_mz: 母离子m/z (当前未使用,保留接口兼容性)
            adduct: 加合离子 (当前未使用,保留接口兼容性)

        Returns:
            Tuple[Optional[float], bool]: (碰撞能数值, is_nce标识)
                - is_nce=False 时数值为eV单位
                - is_nce=True 时数值为NCE百分比(0-100)
                - 无法解析时返回 (None, False)
        """
        import re
        if not raw:
            return (None, False)

        raw = str(raw).strip()

        # ========== NCE格式 (is_nce=True) ==========

        # NCE格式: "NCE 20%", "20% NCE", "NCE20", "20NCE", "20 (NCE)"
        nce_match = re.search(r'NCE\s*(\d+\.?\d*)\s*%?', raw, re.IGNORECASE)
        if nce_match:
            nce_value = float(nce_match.group(1))
            return (nce_value, True)

        # NCE格式: "20(NCE)", "30(NCE)" - 括号内NCE
        nce_parens_match = re.search(r'(\d+\.?\d*)\s*\(\s*NCE\s*\)', raw, re.IGNORECASE)
        if nce_parens_match:
            nce_value = float(nce_parens_match.group(1))
            return (nce_value, True)

        # NCE格式: "20% NCE", "30% NCE" - 百分比后跟NCE
        nce_pct_nce_match = re.match(r'^(\d+\.?\d*)\s*%\s*NCE$', raw, re.IGNORECASE)
        if nce_pct_nce_match:
            nce_value = float(nce_pct_nce_match.group(1))
            return (nce_value, True)

        # HCD格式: "65HCD", "45HCD", "35HCD" -> HCD碰撞能,NCE百分比
        hcd_match = re.match(r'^(\d+\.?\d*)\s*HCD$', raw, re.IGNORECASE)
        if hcd_match:
            nce_value = float(hcd_match.group(1))
            return (nce_value, True)

        # MoNA格式: "35 % (nominal)", "90 % (nominal)" -> NCE百分比
        nce_nominal_match = re.match(r'^(\d+\.?\d*)\s*%\s*\(nominal\)$', raw, re.IGNORECASE)
        if nce_nominal_match:
            nce_value = float(nce_nominal_match.group(1))
            return (nce_value, True)

        # MoNA格式: "35 (nominal)", "90 (nominal)" -> NCE百分比(无%符号)
        nce_only_nominal_match = re.match(r'^(\d+\.?\d*)\s*\(nominal\)$', raw, re.IGNORECASE)
        if nce_only_nominal_match:
            nce_value = float(nce_only_nominal_match.group(1))
            return (nce_value, True)

        # MoNA格式: "65 NCE", "80 NCE", "50 NCE" -> NCE值
        nce_plain_match = re.match(r'^(\d+\.?\d*)\s*NCE$', raw, re.IGNORECASE)
        if nce_plain_match:
            nce_value = float(nce_plain_match.group(1))
            return (nce_value, True)

        # MoNA HCD格式: "HCD (NCE 20-30-40%)" -> HCD+NCE范围,取最高值作为代表
        hcd_nce_range_match = re.search(r'HCD\s*\(NCE\s*(\d+)(?:\s*-\s*(\d+))+(?:\s*%)+\)', raw, re.IGNORECASE)
        if hcd_nce_range_match:
            values = [float(hcd_nce_range_match.group(1))]
            for g in hcd_nce_range_match.groups():
                if g is not None:
                    try:
                        values.append(float(g))
                    except ValueError:
                        pass
            max_nce = max(values)
            return (max_nce, True)

        # MoNA多值nominal格式: "15, 30, 45, 60, 70 or 90 (nominal)" -> 取中位数
        multi_nominal_match = re.match(r'^[\d.,\s]+or\s+(\d+)\s*\(nominal\)$', raw, re.IGNORECASE)
        if multi_nominal_match:
            nce_value = float(multi_nominal_match.group(1))
            return (nce_value, True)

        # MoNA Arrow NCE格式: "5->10%", "30->34%", "15->33%" -> NCE范围,取均值
        arrow_nce_match = re.match(r'^(\d+\.?\d*)\s*->\s*(\d+\.?\d*)\s*%$', raw, re.IGNORECASE)
        if arrow_nce_match:
            low_nce = float(arrow_nce_match.group(1))
            high_nce = float(arrow_nce_match.group(2))
            avg_nce = (low_nce + high_nce) / 2.0
            return (avg_nce, True)

        # MoNA纯NCE百分比格式: "45%", "23%", "50%", "35%" -> NCE百分比
        nce_percent_match = re.match(r'^(\d+\.?\d*)\s*%$', raw, re.IGNORECASE)
        if nce_percent_match:
            nce_value = float(nce_percent_match.group(1))
            return (nce_value, True)

        # MoNA HCD+NCE格式: "HCD 20%", "HCD 60%" -> HCD后的NCE值
        hcd_nce_match = re.match(r'^HCD\s+(\d+\.?\d*)\s*%$', raw, re.IGNORECASE)
        if hcd_nce_match:
            nce_value = float(hcd_nce_match.group(1))
            return (nce_value, True)

        # MassBank stepped NCE范围格式: "Stepped (NCE 20-30-40%)" -> 取最大值
        stepped_range_match = re.search(r'Stepped\s*\(NCE\s*(\d+)(?:\s*-\s*(\d+))+(?:\s*%)+\)', raw, re.IGNORECASE)
        if stepped_range_match:
            values = [float(stepped_range_match.group(1))]
            for g in stepped_range_match.groups():
                if g is not None:
                    try:
                        values.append(float(g))
                    except ValueError:
                        pass
            max_nce = max(values)
            return (max_nce, True)

        # MassBank "20-40%" 格式: NCE百分比范围 -> 取均值
        nce_range_match = re.match(r'^(\d+\.?\d*)\s*-\s*(\d+\.?\d*)\s*%$', raw, re.IGNORECASE)
        if nce_range_match:
            low_nce = float(nce_range_match.group(1))
            high_nce = float(nce_range_match.group(2))
            avg_nce = (low_nce + high_nce) / 2.0
            return (avg_nce, True)

        # MassBank "42% (nominal) with stepped collision energies 30% and 55%" -> 取stepped中最高NCE值
        stepped_nominal_match = re.search(r'stepped\s+collision\s+energies\s+(\d+)\s+and\s+(\d+)', raw, re.IGNORECASE)
        if stepped_nominal_match:
            nce_1 = float(stepped_nominal_match.group(1))
            nce_2 = float(stepped_nominal_match.group(2))
            max_nce = max(nce_1, nce_2)
            return (max_nce, True)

        # MoNA "80 % by Ar 50 %" 格式 -> 多个NCE百分比值，取中位数
        ar_match = re.search(r'(\d+)\s*%\s*by\s*Ar\s*(\d+)\s*%', raw, re.IGNORECASE)
        if ar_match:
            values = [float(ar_match.group(1)), float(ar_match.group(2))]
            median_val = sorted(values)[len(values) // 2]
            return (median_val, True)

        # MassBank "25,60,100% (stepped)" 格式 -> stepped NCE，取中位数
        stepped_nce_pct_match = re.match(r'^(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*%\s*\(stepped\)$', raw, re.IGNORECASE)
        if stepped_nce_pct_match:
            values = [float(stepped_nce_pct_match.group(1)),
                      float(stepped_nce_pct_match.group(2)),
                      float(stepped_nce_pct_match.group(3))]
            median_nce = sorted(values)[len(values) // 2]
            return (median_nce, True)

        # MassBank "NCE_15_30_70" 格式 -> NCE范围，取第二个值
        nce_underscore_match = re.match(r'^NCE_(\d+)_(\d+)_(\d+)$', raw, re.IGNORECASE)
        if nce_underscore_match:
            nce_value = float(nce_underscore_match.group(2))  # 取中间值
            return (nce_value, True)

        # MassBank "NCE 20.30.40" 格式 -> NCE值用点分隔，取中位数
        nce_dot_match = re.match(r'^NCE\s+([\d.]+)$', raw, re.IGNORECASE)
        if nce_dot_match:
            values_str = nce_dot_match.group(1).replace('.', ' ')
            values = [float(v) for v in values_str.split() if v]
            if values:
                median_nce = sorted(values)[len(values) // 2]
                return (median_nce, True)

        # MassBank "15, 30, 45, 60, 70 or 90 (nominal)" 格式 -> 取最后一个值
        comma_nominal_match = re.match(r'^([\d.,\s]+or\s+\d+)\s*\(nominal\)$', raw, re.IGNORECASE)
        if comma_nominal_match:
            # 取 "or" 后面的值
            or_match = re.search(r'or\s+(\d+)', raw)
            if or_match:
                nce_value = float(or_match.group(1))
                return (nce_value, True)

        # MoNA stepped NCE格式: "15, 25, 35 stepped NCE", "NCE 20,40,60" -> 取中位数
        stepped_nce_match = re.search(r'([\d,\s]+)\s*stepped\s+NCE', raw, re.IGNORECASE)
        if stepped_nce_match:
            values_str = stepped_nce_match.group(1).replace(',', ' ')
            values = [float(v) for v in values_str.split() if v]
            if values:
                median_nce = sorted(values)[len(values) // 2]
                return (median_nce, True)

        # MassBank "10-35,ramp" 格式 -> NCE百分比范围+ramp标识 -> 取均值
        ramp_comma_match = re.match(r'^(\d+\.?\d*)\s*-\s*(\d+\.?\d*)\s*,\s*ramp$', raw, re.IGNORECASE)
        if ramp_comma_match:
            low = float(ramp_comma_match.group(1))
            high = float(ramp_comma_match.group(2))
            avg_nce = (low + high) / 2.0
            return (avg_nce, True)

        # MassBank/MoNA逗号分隔格式: "20, 30, 45", "25,60,100% (stepped)", "NCE 20,40,60" -> 取中位数
        comma_values_match = re.match(r'^(?:NCE\s+)?([\d.,\s]+)(?:\s*\(stepped\))?$', raw, re.IGNORECASE)
        if comma_values_match and ',' in raw:
            values_str = comma_values_match.group(1).replace(',', ' ')
            values = [float(v) for v in values_str.split() if v]
            if values:
                median_val = sorted(values)[len(values) // 2]
                # 如果值都小于等于100，可能是NCE百分比
                if all(v <= 100 for v in values):
                    return (median_val, True)

        # MassBank "HCD 90" 格式 -> HCD后跟数值，HCD通常表示NCE百分比
        cid_hcd_match = re.match(r'^(CID|HCD)\s+(\d+\.?\d*)$', raw, re.IGNORECASE)
        if cid_hcd_match:
            value = float(cid_hcd_match.group(2))
            ce_type = cid_hcd_match.group(1).upper()
            if ce_type == 'HCD':
                return (value, True)  # HCD通常是NCE百分比
            else:
                return (value, False)  # CID通常是eV

        # MoNA "30�C50%", "30�C>50%" 格式 -> 损坏的百分比格式，提取数值
        damaged_pct_match = re.search(r'(\d+)\s*[^0-9\s]*\s*(\d+)\s*%', raw, re.IGNORECASE)
        if damaged_pct_match:
            low_nce = float(damaged_pct_match.group(1))
            high_nce = float(damaged_pct_match.group(2))
            avg_nce = (low_nce + high_nce) / 2.0
            return (avg_nce, True)

        # MoNA "160-0.41mz or 15 (mz>350) nominal units" 格式 -> 取15作为nominal值
        mz_nominal_match = re.search(r'(\d+)\s*\(mz\s*>\s*\d+\)\s*nominal\s*units', raw, re.IGNORECASE)
        if mz_nominal_match:
            nce_value = float(mz_nominal_match.group(1))
            return (nce_value, True)

        # ========== eV格式 (is_nce=False) ==========

        # 纯数字: "35", "35.5", "-35"
        match = re.match(r'^(-?\d+\.?\d*)$', raw)
        if match:
            return (float(match.group(1)), False)

        # 数字+单位: "35 eV", "35eV", "35ev", "35 V", "35V"
        match = re.match(r'^(-?\d+\.?\d*)\s*(?:eV|ev|EV|V)?$', raw, re.IGNORECASE)
        if match:
            return (float(match.group(1)), False)

        # 范围格式: "20-40 eV", "20~40 eV" -> 取均值
        range_match = re.match(r'^(-?\d+\.?\d*)\s*[-~]\s*(-?\d+\.?\d*)\s*(?:eV|ev)?$', raw, re.IGNORECASE)
        if range_match:
            low, high = float(range_match.group(1)), float(range_match.group(2))
            return ((low + high) / 2, False)

        # MoNA格式: "Ramp 18.9-28.4 eV", "RAMP 20.3-30.5 eV" -> 取均值
        ramp_match = re.match(r'^Ramp\s+(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*eV$', raw, re.IGNORECASE)
        if ramp_match:
            low, high = float(ramp_match.group(1)), float(ramp_match.group(2))
            return ((low + high) / 2, False)

        # MoNA格式: "Ramp 5-60 V" -> 电压范围,取均值
        ramp_v_match = re.match(r'^Ramp\s+(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*V$', raw, re.IGNORECASE)
        if ramp_v_match:
            low, high = float(ramp_v_match.group(1)), float(ramp_v_match.group(2))
            return ((low + high) / 2, False)

        # MoNA格式: "65 eV FT-MS", "35 eV IT-MS" -> eV+仪器类型,提取数值
        ev_with_instrument_match = re.match(r'^(\d+\.?\d*)\s*eV\s*', raw, re.IGNORECASE)
        if ev_with_instrument_match:
            return (float(ev_with_instrument_match.group(1)), False)

        # MoNA HCD格式: "hcd30.00", "HCD30" -> HCD碰撞能，这里作为eV
        hcd_lower_match = re.match(r'^hcd(\d+\.?\d*)$', raw, re.IGNORECASE)
        if hcd_lower_match:
            ce_value = float(hcd_lower_match.group(1))
            return (ce_value, False)

        # MoNA Arrow格式: "10->40V", "25->35V" -> 电压范围,取均值
        arrow_v_match = re.match(r'^(\d+\.?\d*)\s*->\s*(\d+\.?\d*)\s*V$', raw, re.IGNORECASE)
        if arrow_v_match:
            low = float(arrow_v_match.group(1))
            high = float(arrow_v_match.group(2))
            return ((low + high) / 2, False)

        # MoNA kV格式: "20 kV" -> 千伏转换为eV (1 kV = 1000 eV)
        kv_match = re.match(r'^(\d+\.?\d*)\s*kV$', raw, re.IGNORECASE)
        if kv_match:
            return (float(kv_match.group(1)) * 1000, False)

        # MoNA CE+NCE格式: "CE90", "CE75", "CE60", "CE45", "CE30", "CE15" -> 作为eV
        ce_nce_match = re.match(r'^CE(\d+)$', raw, re.IGNORECASE)
        if ce_nce_match:
            ce_value = float(ce_nce_match.group(1))
            return (ce_value, False)

        # MoNA混合格式: "Ramp 17.2-25.8 eV 30 eV" -> 取最后一个数值
        ramp_hybrid_match = re.search(r'(\d+\.?\d*)\s*eV$', raw, re.IGNORECASE)
        if ramp_hybrid_match:
            return (float(ramp_hybrid_match.group(1)), False)

        # MoNA欧洲格式: "Ramp 22,9-34.3 eV" -> 逗号作为小数分隔符
        ramp_eu_match = re.match(r'^Ramp\s+(\d+[,.]\d*)\s*[-–]\s*(\d+\.?\d*)\s*eV$', raw, re.IGNORECASE)
        if ramp_eu_match:
            low_str = ramp_eu_match.group(1).replace(',', '.')
            low = float(low_str)
            high = float(ramp_eu_match.group(2))
            return ((low + high) / 2, False)

        # MassBank "Ramped collision energies of 40 V" 格式 -> 直接取数值
        ramped_v_match = re.search(r'Ramped\s+collision\s+energies\s+of\s+(\d+\.?\d*)\s*V', raw, re.IGNORECASE)
        if ramped_v_match:
            return (float(ramped_v_match.group(1)), False)

        # MassBank "Ramped collision energies of 20 to 40 V" 格式 -> 取均值
        ramped_v_range_match = re.search(r'Ramped\s+collision\s+energies\s+of\s+(\d+\.?\d*)\s+to\s+(\d+\.?\d*)\s*V', raw, re.IGNORECASE)
        if ramped_v_range_match:
            low = float(ramped_v_range_match.group(1))
            high = float(ramped_v_range_match.group(2))
            return ((low + high) / 2, False)

        # MoNA "35 CID" 格式 -> CID碰撞能，取数值
        cid_match = re.match(r'^(\d+\.?\d*)\s*CID$', raw, re.IGNORECASE)
        if cid_match:
            return (float(cid_match.group(1)), False)

        # MoNA "--" 格式 -> 无效数据
        if raw.strip() == '--':
            return (None, False)

        # MoNA "0.6�C>1.0V" 格式 -> 提取数值
        damaged_match = re.search(r'(\d+\.?\d*)\s*[^0-9\s.]+\s*(\d+\.?\d*)\s*V', raw, re.IGNORECASE)
        if damaged_match:
            low = float(damaged_match.group(1))
            high = float(damaged_match.group(2))
            return ((low + high) / 2, False)

        # MoNA "scaled by m/z" 格式 -> 无法解析
        if 'scaled by m/z' in raw.lower():
            return (None, False)

        # MassBank "15 / 50" 格式 -> 分数形式的CE，取第一个值作为eV
        slash_match = re.match(r'^(-?\d+\.?\d*)\s*/\s*(\d+\.?\d*)$', raw)
        if slash_match:
            return (float(slash_match.group(1)), False)

        # MassBank "-10, -35, -60V" 格式 -> 负电压值列表，取中位数
        neg_voltage_list_match = re.match(r'^(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)V$', raw)
        if neg_voltage_list_match:
            values = [float(neg_voltage_list_match.group(1)),
                      float(neg_voltage_list_match.group(2)),
                      float(neg_voltage_list_match.group(3))]
            median_val = sorted(values)[len(values) // 2]
            return (abs(median_val), False)

        # MassBank "Ramp 10-30 kV" 格式 -> kV范围，转换为eV
        ramp_kv_match = re.match(r'^Ramp\s+(\d+\.?\d*)\s*-\s*(\d+\.?\d*)\s*kV$', raw, re.IGNORECASE)
        if ramp_kv_match:
            low = float(ramp_kv_match.group(1))
            high = float(ramp_kv_match.group(2))
            avg_kv = (low + high) / 2.0
            return (avg_kv * 1000, False)

        # MassBank "200-500-650 (Argon)" 格式 -> 多个能量值，取中位数
        argon_match = re.match(r'^(\d+)\s*-\s*(\d+)\s*-\s*(\d+)\s*\(Argon\)$', raw, re.IGNORECASE)
        if argon_match:
            values = [float(argon_match.group(1)),
                      float(argon_match.group(2)),
                      float(argon_match.group(3))]
            median_val = sorted(values)[len(values) // 2]
            return (median_val, False)

        # MassBank "SORI CID" 格式 -> SORI-CID，无法给出具体能量
        if 'SORI' in raw.upper():
            return (None, False)

        # MassBank "n.d." 格式 -> Not determined
        if raw.strip().lower() == 'n.d.':
            return (None, False)

        # MoNA "70(", "30(" 格式 -> 可能是损坏的 "70%" 或 "30%"
        truncated_pct_match = re.match(r'^(\d+)\($', raw)
        if truncated_pct_match:
            ce_value = float(truncated_pct_match.group(1))
            return (ce_value, False)

        # MoNA "scaled 80 (m/z=200) to 110 (m/z=120)" 格式 -> 取最后一个数值
        scaled_match = re.search(r'to\s+(\d+\.?\d*)\s*\(', raw, re.IGNORECASE)
        if scaled_match:
            return (float(scaled_match.group(1)), False)

        # MoNA "ceV" 格式 -> 可能是损坏的 "35 eV"
        cev_match = re.match(r'^c*eV$', raw, re.IGNORECASE)
        if cev_match:
            return (None, False)

        # MoNA "70(" 格式 -> 可能是 "70%" 损坏
        mona_paren_match = re.match(r'^(\d+)\($', raw)
        if mona_paren_match:
            ce_value = float(mona_paren_match.group(1))
            return (ce_value, False)

        # MassBank "-10, -35, -60" 格式 -> 负电压值列表(无V后缀)，取中位数
        neg_voltage_no_v_match = re.match(r'^(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)$', raw)
        if neg_voltage_no_v_match:
            values = [float(neg_voltage_no_v_match.group(1)),
                      float(neg_voltage_no_v_match.group(2)),
                      float(neg_voltage_no_v_match.group(3))]
            median_val = sorted(values)[len(values) // 2]
            return (abs(median_val), False)

        # MoNA "ceV" 可能是 "35 eV" 的错误拼写
        if raw.strip().lower() == 'cev':
            return (None, False)

        # MassBank "25V �� 15V CES" 格式 -> 电压值，取较高的
        ces_voltage_match = re.search(r'(\d+)\s*V\s*\D+\s*(\d+)\s*V', raw, re.IGNORECASE)
        if ces_voltage_match:
            v1 = float(ces_voltage_match.group(1))
            v2 = float(ces_voltage_match.group(2))
            return (max(v1, v2), False)

        # MassBank "30 V (ramped)" 格式 -> ramped电压
        ramped_v_parens_match = re.search(r'(\d+)\s*V\s*\(\s*ramped\s*\)', raw, re.IGNORECASE)
        if ramped_v_parens_match:
            return (float(ramped_v_parens_match.group(1)), False)

        # MassBank "Ramped" 格式 -> 没有具体数值
        if raw.strip().lower() == 'ramped':
            return (None, False)

        # MassBank "NA" 格式 -> Not Available
        if raw.strip().upper() == 'NA':
            return (None, False)

        # MassBank "25V CES 15V" 格式 -> 电压CES格式
        ces_format_match = re.match(r'^(\d+)\s*V\s+CES\s+(\d+)\s*V$', raw, re.IGNORECASE)
        if ces_format_match:
            v1 = float(ces_format_match.group(1))
            v2 = float(ces_format_match.group(2))
            return (max(v1, v2), False)

        return (None, False)

    @staticmethod
    def parse_peaks_from_text(text: str) -> List[List[float]]:
        """
        从文本解析峰列表

        支持格式:
        - JSON: "[[100.0, 0.5], [200.0, 0.3]]"
        - 空格分隔: "100.0 0.5\\n200.0 0.3"
        - MGF格式: "100.0 0.5 200.0 0.3" (空格分隔,每对m/z intensity)

        Args:
            text: 峰列表文本

        Returns:
            List[List[float]]: [[m/z, intensity], ...]
        """
        import json
        import re

        if not text:
            return []

        text = text.strip()

        # 尝试JSON格式
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return [[float(mz), float(intensity)] for mz, intensity in data]
        except json.JSONDecodeError:
            pass

        # 空格分隔格式: "100.0 0.5 200.0 0.3" 或 "100.0 0.5\n200.0 0.3"
        tokens = text.split()
        peaks = []
        for i in range(0, len(tokens) - 1, 2):
            try:
                mz = float(tokens[i])
                intensity = float(tokens[i + 1])
                peaks.append([mz, intensity])
            except ValueError:
                continue
        if peaks:
            return peaks

        return []
