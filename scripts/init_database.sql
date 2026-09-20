-- SpecMolModel6 数据库初始化脚本
-- 版本: 1.0
-- 创建日期: 2026-04-10

-- ============================================================
-- 表结构定义
-- ============================================================

-- molecules 表：化合物信息
CREATE TABLE IF NOT EXISTS molecules (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    source              TEXT NOT NULL,           -- 'PubChem', 'CASMI-only'
    original_id         TEXT,                    -- 原始数据库ID
    inchi               TEXT,
    smiles              TEXT,
    inchikey1           TEXT,                    -- InChIKey第一部分(14字符,二维结构哈希)
    inchikey2           TEXT,                    -- InChIKey第二部分(10字符,手性信息哈希)
    name                TEXT,
    formula             TEXT,
    monoisotopic_mass   REAL,
    is_anchor           INTEGER DEFAULT 0,       -- 0/1, 是否为锚定分子
    anchor_rank         INTEGER,                 -- 锚定分子序号(1-K), NULL if not anchor
    has_confounder      INTEGER DEFAULT 0,       -- 0/1, 是否已补充混淆关系(阶段二)
    cached_3d_coords    BLOB,                    -- 预计算的3D坐标, 阶段二填充
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    UNIQUE(source, original_id)
);

-- 索引
CREATE INDEX IF NOT EXISTS idx_molecules_inchikey1 ON molecules(inchikey1);
CREATE INDEX IF NOT EXISTS idx_molecules_inchikey2 ON molecules(inchikey2);
CREATE INDEX IF NOT EXISTS idx_molecules_inchikey ON molecules(inchikey1, inchikey2);
CREATE INDEX IF NOT EXISTS idx_molecules_mass ON molecules(monoisotopic_mass);
CREATE INDEX IF NOT EXISTS idx_molecules_anchor ON molecules(is_anchor) WHERE is_anchor = 1;
CREATE INDEX IF NOT EXISTS idx_molecules_confounder ON molecules(has_confounder) WHERE has_confounder = 1;
CREATE INDEX IF NOT EXISTS idx_molecules_source ON molecules(source);

-- spectra 表：质谱信息
CREATE TABLE IF NOT EXISTS spectra (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    molecule_id         INTEGER NOT NULL,        -- FK -> molecules(id)
    source              TEXT NOT NULL,            -- 'MoNA', 'MassBank', 'GNPS', 'NIST', 'CASMI'
    original_id         TEXT,                     -- 原始数据库ID
    ms_level            INTEGER NOT NULL,         -- 1 or 2
    collision_energy    REAL,                     -- 碰撞能数值 (eV或NCE百分比,取决于is_nce)
    is_nce              INTEGER DEFAULT 0,         -- 0=collision_energy单位为eV, 1=collision_energy单位为NCE百分比(0-100)
    instrument_type     TEXT,                     -- 仪器类型, nullable
    instrument          TEXT,                     -- 仪器名称, nullable
    ion_mode            TEXT,                     -- 'positive', 'negative', 或 NULL
    peaks_json          TEXT NOT NULL,            -- [[m/z, intensity], ...]
    precursor_mz        REAL,                     -- 母离子m/z
    formula             TEXT,                     -- 分子式(如提供)
    adduct              TEXT,                     -- 加合离子,如 [M+H]+, [M-H]-

    -- 以下字段阶段二填充
    fragment_tree_json  TEXT,                     -- MAGMa碎片树标注

    is_test             INTEGER DEFAULT 0,       -- 是否为测试集(1=测试,0=训练)
    is_commercial       INTEGER DEFAULT 0,       -- 是否商业数据(如NIST)
    is_virtual          INTEGER DEFAULT 0,       -- 是否虚拟谱(1=CFM-ID生成,0=真实谱)
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (molecule_id) REFERENCES molecules(id)
);

-- 索引
CREATE INDEX IF NOT EXISTS idx_spectra_molecule ON spectra(molecule_id);
CREATE INDEX IF NOT EXISTS idx_spectra_source ON spectra(source);
CREATE INDEX IF NOT EXISTS idx_spectra_test ON spectra(is_test) WHERE is_test = 1;
CREATE INDEX IF NOT EXISTS idx_spectra_commercial ON spectra(is_commercial) WHERE is_commercial = 1;
CREATE INDEX IF NOT EXISTS idx_spectra_virtual ON spectra(is_virtual) WHERE is_virtual = 1;
CREATE INDEX IF NOT EXISTS idx_spectra_ms_level ON spectra(ms_level);
CREATE INDEX IF NOT EXISTS idx_spectra_precursor ON spectra(precursor_mz);

-- spectrum_annotations 表：碎片树注解
CREATE TABLE IF NOT EXISTS spectrum_annotations (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    spectrum_id         INTEGER NOT NULL,        -- FK -> spectra(id)
    method              TEXT NOT NULL,            -- 'MAGMa', 'CFM-ID', 'manual'
    annotation_json     TEXT NOT NULL,           -- 注解内容(JSON)
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (spectrum_id) REFERENCES spectra(id),
    UNIQUE(spectrum_id, method)
);

CREATE INDEX IF NOT EXISTS idx_annotations_spectrum ON spectrum_annotations(spectrum_id);

-- confounder_relations 表：混淆关系 (阶段二填充)
CREATE TABLE IF NOT EXISTS confounder_relations (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    molecule_id         INTEGER NOT NULL,        -- 目标分子
    confounder_id       INTEGER NOT NULL,        -- 混淆分子
    relationship_type   TEXT NOT NULL,            -- 'isomer', 'same_mass', 'random', 'similar_structure'
    mass_diff           REAL,                     -- 质量差(Da)
    similarity_score    REAL,                     -- 结构相似度(0-1), 如用Morgan指纹计算
    source              TEXT,                     -- 'MS1_filter', 'manual', 'CFM-ID'
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (molecule_id) REFERENCES molecules(id),
    FOREIGN KEY (confounder_id) REFERENCES molecules(id),
    UNIQUE(molecule_id, confounder_id)
);

CREATE INDEX IF NOT EXISTS idx_confounder_mol ON confounder_relations(molecule_id);
CREATE INDEX IF NOT EXISTS idx_confounder_conf ON confounder_relations(confounder_id);
CREATE INDEX IF NOT EXISTS idx_confounder_type ON confounder_relations(relationship_type);

-- anchor_spectra 表：锚定质谱
CREATE TABLE IF NOT EXISTS anchor_spectra (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    anchor_molecule_id      INTEGER NOT NULL,    -- FK -> molecules(id)
    spectrum_id             INTEGER NOT NULL,    -- FK -> spectra(id)
    precomputed_encoding    BLOB,                -- 预计算的锚定质谱编码, 阶段二计算
    encoding_dim            INTEGER,             -- 编码维度(如512)
    created_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (anchor_molecule_id) REFERENCES molecules(id),
    FOREIGN KEY (spectrum_id) REFERENCES spectra(id),
    UNIQUE(anchor_molecule_id)
);

CREATE INDEX IF NOT EXISTS idx_anchor_molecule ON anchor_spectra(anchor_molecule_id);

-- ============================================================
-- 辅助视图
-- ============================================================

-- 分子-质谱计数视图
CREATE VIEW IF NOT EXISTS v_molecule_spectrum_counts AS
SELECT
    m.id,
    m.smiles,
    m.formula,
    m.inchikey1,
    m.inchikey2,
    m.is_anchor,
    m.is_test,
    COUNT(s.id) as spectrum_count,
    SUM(CASE WHEN s.ms_level = 2 THEN 1 ELSE 0 END) as ms2_count
FROM molecules m
LEFT JOIN spectra s ON m.id = s.molecule_id
GROUP BY m.id;

-- 锚定分子视图
CREATE VIEW IF NOT EXISTS v_anchor_molecules AS
SELECT
    m.*,
    a.spectrum_id as anchor_spectrum_id,
    a.precomputed_encoding,
    a.encoding_dim,
    a.id as anchor_record_id
FROM molecules m
JOIN anchor_spectra a ON m.id = a.anchor_molecule_id
WHERE m.is_anchor = 1
ORDER BY a.anchor_molecule_id;

-- 测试集统计视图
CREATE VIEW IF NOT EXISTS v_test_set_stats AS
SELECT
    s.source,
    COUNT(DISTINCT s.molecule_id) as molecule_count,
    COUNT(s.id) as spectrum_count
FROM spectra s
WHERE s.is_test = 1
GROUP BY s.source;

-- 商业数据统计视图
CREATE VIEW IF NOT EXISTS v_commercial_data_stats AS
SELECT
    source,
    COUNT(DISTINCT molecule_id) as molecule_count,
    COUNT(id) as spectrum_count
FROM spectra
WHERE is_commercial = 1
GROUP BY source;

-- ============================================================
-- 数据统计存储过程（可选，用于定期更新统计）
-- ============================================================

CREATE TABLE IF NOT EXISTS data_statistics (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    stat_name           TEXT NOT NULL UNIQUE,
    stat_value          INTEGER,
    stat_text           TEXT,
    updated_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 初始统计记录
INSERT OR REPLACE INTO data_statistics (stat_name, stat_text, updated_at) VALUES
    ('schema_version', '1.0', CURRENT_TIMESTAMP),
    ('tables_created', 'molecules, spectra, spectrum_annotations, confounder_relations, anchor_spectra', CURRENT_TIMESTAMP);

-- ============================================================
-- 触发器：自动更新 updated_at
-- ============================================================

CREATE TRIGGER IF NOT EXISTS tr_molecules_updated
AFTER UPDATE ON molecules
BEGIN
    UPDATE molecules SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
END;

CREATE TRIGGER IF NOT EXISTS tr_spectra_updated
AFTER UPDATE ON spectra
BEGIN
    UPDATE spectra SET created_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
END;
