"""
信息论基因组 — 满秩遗传设计 / Information Theory Genome — Full-Rank Genetic Design
================================
Genome = carrier of mutual information across time.
基因组 = 跨时间的互信息载体。
No genome → I(parent; child) = 0 → no inheritance → no evolution → no life.
没有基因组 → I(parent; child) = 0 → 没有遗传 → 没有进化 → 没有生命。

Design Principles / 设计原则:
1. Each gene controls an independent behavioral dimension (full-rank mapping) / 每个基因控制一个独立的行为维度（满秩映射）
2. Sparse cross-regulation between genes (GRN, ε ≈ 0.1) / 基因间有稀疏交叉调控（GRN，ε ≈ 0.1）
3. Mutation rate constrained by Eigen error catastrophe threshold / 突变率受 Eigen 误差灾难阈值约束
4. ATP cost priced by Landauer principle / ATP 成本由 Landauer 原理定价

Sources / 出处:
- Darwin (1859): Variation + Inheritance + Selection / 变异 + 遗传 + 选择
- Fisher (1930): Fundamental Theorem of Natural Selection / 自然选择的基本定理
- Eigen (1971): Error Catastrophe Threshold / 误差灾难阈值
- Price (1970): Δz̄ = Cov(w,z)/w̄
"""

import numpy as np
import json
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from info_theory import (
    shannon_entropy, mutual_information, hill,
    eigen_error_threshold, check_eigen_threshold,
    landauer_cost, information_content
)


# ═══════════════════════════════════════════════════════════
#  Gene Definition — Each Gene = Independent Behavioral Dimension / 基因定义 — 每个基因 = 一个独立的行为维度
# ═══════════════════════════════════════════════════════════

# 25 behavioral genes + 1 meta gene (mutation_rate) / 25 个行为基因 + 1 个元基因 (mutation_rate)
# Each gene: (name, pathway, default_value, description) / 每个基因: (name, pathway, default_value, description)
GENE_CATALOG = [
    # === Morphogen System (Morphogenesis / 形态发生) ===
    ("hh",   "Hedgehog", 0.5, "Thinking depth: high=deep, low=quick / 思考深度: 高=追根溯源, 低=快速回答"),
    ("ptc",  "Hedgehog", 0.5, "Abstraction tolerance: high=theoretical, low=concrete / 抽象耐受: 高=理论, 低=具体"),
    ("ci",   "Hedgehog", 0.5, "Temperature: high=divergent, low=convergent / 温度控制: 高=发散, 低=收敛"),
    ("wg",   "Wnt",      0.5, "Imagination: high=creative, low=conservative / 想象力: 高=创造性, 低=保守"),
    ("arm",  "Wnt",      0.5, "Commitment: high=persistent, low=flexible / 承诺度: 高=坚持方向, 低=灵活切换"),
    ("dpp",  "BMP",      0.5, "Rigor: high=precise, low=vague / 严谨度: 高=精确, 低=模糊"),
    ("mad",  "BMP",      0.5, "Citation: high=cited, low=intuitive / 引用驱动: 高=引经据典, 低=直觉"),

    # === Notch System (Role Differentiation / 角色分化) ===
    ("N",    "Notch",    0.5, "Neighbor awareness: high=sensitive, low=independent / 邻居感知: 高=敏感于他人, 低=独立"),
    ("Dl",   "Notch",    0.5, "Broadcast: high=influential, low=quiet / 广播强度: 高=影响力大, 低=安静"),
    ("Su_H", "Notch",    0.5, "Specialization: high=specialist, low=generalist / 专业化: 高=专精, 低=通才"),

    # === Metabolism (Metabolism / 代谢) ===
    ("InR",  "Insulin",  0.5, "Resource: high=frugal, low=wasteful / 资源敏感: 高=精打细算, 低=挥霍"),
    ("FOXO", "Insulin",  0.5, "Survival: high=conservative, low=risky / 生存模式: 高=保守, 低=冒险"),
    ("chico","Insulin",  0.5, "Efficiency: high=efficient, low=wasteful / 效率: 高=用最少资源做最多, 低=浪费"),

    # === Immune System (Immune System / 免疫/错误检测) ===
    ("Toll", "Toll",     0.5, "Error sensitivity: high=strict, low=tolerant / 错误敏感: 高=严格检查, 低=容忍错误"),
    ("spz",  "Toll",     0.5, "Alarm: high=alarmist, low=calm / 警报阈值: 高=容易报警, 低=镇定"),
    ("Rel",  "Imd",      0.5, "Correction: high=strong, low=mild / 纠错力度: 高=强力修正, 低=轻微调整"),

    # === Population Control (Population Control / 种群控制) ===
    ("hpo",  "Hippo",    0.5, "Growth inhibition: high=controlled, low=expansive / 生长抑制: 高=控制规模, 低=放任扩张"),
    ("yki",  "Hippo",    0.5, "Growth drive: high=expansive, low=content / 生长驱动: 高=积极扩张, 低=安于现状"),

    # === Proliferation (Proliferation / 繁殖) ===
    ("Egfr", "EGFR",     0.5, "Opportunity: high=opportunistic, low=passive / 机会感知: 高=善于发现机会, 低=等待"),
    ("Ras",  "EGFR",     0.5, "Signal: high=amplified, low=blunt / 信号放大: 高=小信号大反应, 低=钝感"),
    ("MAPK", "EGFR",     0.5, "Decisiveness: high=fast, low=hesitant / 果断性: 高=快速决策, 低=犹豫"),

    # === Learning (Learning and Memory / 学习/记忆) ===
    ("dnc",  "MushroomBody", 0.5, "Forgetting: high=fast, low=photographic / 遗忘率: 高=快速遗忘, 低=过目不忘"),
    ("rut",  "MushroomBody", 0.5, "Learning: high=fast, low=slow / 学习率: 高=快速学习, 低=缓慢"),
    ("CREB", "MushroomBody", 0.5, "Consolidation: high=long-term, low=short-term / 记忆固化: 高=长期记忆, 低=短期记忆"),

    # === Basal (Basal / 基础) ===
    ("mu",   "Basal",    0.08, "Mutation rate: per gene per generation probability / 突变率: 每基因每代突变概率"),
]

# Index of behavioral genes (excluding mu) / 行为基因（不含 mu）的索引
BEHAVIOR_GENES = [g[0] for g in GENE_CATALOG if g[0] != "mu"]
N_BEHAVIOR = len(BEHAVIOR_GENES)  # 24 (26 total - mu - one excluded)


# ═══════════════════════════════════════════════════════════
#  Gene Regulatory Network (GRN) — Full-Rank Mapping Matrix / 基因调控网络 (GRN) — 满秩映射矩阵
# ═══════════════════════════════════════════════════════════

def build_grn_matrix(epsilon: float = 0.1, seed: int = 42) -> np.ndarray:
    """
    Build Gene→Phenotype Mapping Matrix M ∈ R^{25×25} / 构建基因→表型的映射矩阵 M ∈ R^{25×25}

    M = I + ε·R

    I = Identity matrix (ensures full rank: each gene primarily controls one dimension)
    I = 单位矩阵 (保证满秩: 每个基因主控一个维度)
    ε·R = Sparse cross-regulation (simulates pleiotropic effects)
    ε·R = 稀疏交叉调控 (模拟 pleiotropic 效应)

    rank(M) = 25 (full rank), because I's eigenvalues are all 1,
    rank(M) = 25 (满秩), 因为 I 的特征值全为 1,
    ε·R perturbation < 1 (Gershgorin circle theorem),
    ε·R 的扰动 < 1 (Gershgorin 圆盘定理),
    So M's eigenvalues are all > 0.
    所以 M 的特征值全 > 0.

    Biological correspondence / 生物学对应:
    - I diagonal = each gene's "main effect" (cis-regulation) / I 的对角线 = 每个基因的"主效应" (cis-regulation)
    - ε·R = cross-regulation between genes (trans-regulation) / ε·R = 基因间的交叉调控 (trans-regulation)
    - Sparsity = not all genes regulate each other (real GRN feature) / 稀疏性 = 不是所有基因都互相调控（真实 GRN 的特征）
    """
    rng = np.random.RandomState(seed)
    I = np.eye(N_BEHAVIOR)

    # 稀疏随机矩阵: 约 20% 的位置非零
    R = rng.randn(N_BEHAVIOR, N_BEHAVIOR)
    mask = rng.random((N_BEHAVIOR, N_BEHAVIOR)) < 0.2
    R = R * mask
    np.fill_diagonal(R, 0)  # 对角线已由 I 处理

    M = I + epsilon * R
    return M


# Global GRN matrix (all genomes share the same regulatory network) / 全局 GRN 矩阵（所有基因组共享同一个调控网络）
GRN_MATRIX = build_grn_matrix()


# ═══════════════════════════════════════════════════════════
#  Genome Class / Genome 类
# ═══════════════════════════════════════════════════════════

@dataclass
class Genome:
    """
    Information-Theoretic Genome / 信息论基因组

    Core attributes / 核心属性:
    - genes: Dict[str, float] — 26 gene expression values [0, 1] / 26 个基因的表达值 [0, 1]
    - name: str — Individual name / 个体名称
    - generation: int — Generation number / 第几代
    - parent: Optional[str] — Parent name / 亲代名称
    - grn: np.ndarray — Gene regulatory network matrix (25×25) / 基因调控网络矩阵 (25×25)

    Information-theoretic attributes / 信息论属性:
    - Genome information content ≈ 25 × 3.32 bit = 83 bit (assuming ~10 levels per gene)
    - 基因组信息量 ≈ 25 × 3.32 bit = 83 bit (假设每个基因有效精度 ~10 级)
    - Actual information calculated by shannon_entropy / 实际信息量由 shannon_entropy 计算
    - Full-rank mapping ensures: I(genome; phenotype) ≈ H(genome) / 满秩映射保证: I(genome; phenotype) ≈ H(genome)
    """
    name: str
    genes: Dict[str, float] = field(default_factory=dict)
    generation: int = 0
    parent: Optional[str] = None
    mutations_log: List[str] = field(default_factory=list)
    grn: np.ndarray = field(default_factory=lambda: GRN_MATRIX.copy())

    def __post_init__(self):
        if not self.genes:
            for gene_name, _, default, _ in GENE_CATALOG:
                self.genes[gene_name] = default

    # ─── Phenotype Mapping (Full-Rank) / 表型映射 (满秩) ───────────────────────────────

    def gene_vector(self) -> np.ndarray:
        """Genome's 25-dimensional behavior vector (excluding mu) / 基因组的 25 维行为向量 (不含 mu)"""
        return np.array([self.genes[g] for g in BEHAVIOR_GENES])

    def phenotype_vector(self) -> np.ndarray:
        """
        Phenotype = GRN × Gene Vector / 表型 = GRN × 基因向量

        p = M · g

        rank(M) = 25 → mapping from gene space to phenotype space is full-rank
        rank(M) = 25 → 基因空间到表型空间的映射是满秩的
        → any direction mutation visible in phenotype / → 任何方向的突变都会在表型中可见
        → selection can act on every gene / → 选择可以作用于每一个基因
        → Price equation Cov(w_i, z_i) ≠ 0 for all i / → Price 方程的 Cov(w_i, z_i) ≠ 0 对所有 i
        """
        g = self.gene_vector()
        p = self.grn @ g
        # 归一化到 [0, 1] — sigmoid 压缩
        return 1.0 / (1.0 + np.exp(-4 * (p - np.mean(p))))

    def phenotype_dict(self) -> Dict[str, float]:
        """Phenotype in dictionary form, for readability / 表型的字典形式，方便阅读"""
        p = self.phenotype_vector()
        return {gene: float(val) for gene, val in zip(BEHAVIOR_GENES, p)}

    # ─── Information-Theoretic Metrics / 信息论度量 ──────────────────────────────────

    def genome_entropy(self) -> float:
        """Shannon entropy of genome (bit) / 基因组的 Shannon 熵 (bit)"""
        return information_content(self.gene_vector())

    def effective_bits(self) -> float:
        """
        Effective Information = Genome Entropy × rank(GRN) / N / 有效信息量 = 基因组熵 × rank(GRN) / N

        When full-rank: effective_bits ≈ genome_entropy / 满秩时: effective_bits ≈ genome_entropy
        When rank-deficient: effective_bits < genome_entropy (information wasted) / 秩亏时: effective_bits < genome_entropy (信息被浪费)
        """
        rank = np.linalg.matrix_rank(self.grn)
        return self.genome_entropy() * rank / N_BEHAVIOR

    def phenotype_distance(self, other: 'Genome') -> float:
        """
        Distance between two genomes in phenotype space / 两个基因组在表型空间中的距离

        用满秩表型向量计算欧氏距离。
        Calculate Euclidean distance using full-rank phenotype vectors.
        距离 > 0 意味着选择可以区分这两个基因组。
        Distance > 0 means selection can distinguish between these two genomes.
        """
        return float(np.linalg.norm(
            self.phenotype_vector() - other.phenotype_vector()
        ))

    # ─── Behavior Extraction (for Agent) / 行为提取 (给 agent 用) ─────────────────────

    def behavior_profile(self) -> Dict[str, str]:
        """
        生成人类可读的行为画像 / Generate Human-Readable Behavioral Profile

        只报告偏离中性值 (0.5) 超过阈值的基因。
        Only report genes that deviate from neutral (0.5) beyond threshold.
        """
        pheno = self.phenotype_dict()
        profile = {}
        for gene_name, _, _, desc in GENE_CATALOG:
            if gene_name == "mu":
                continue
            val = pheno.get(gene_name, 0.5)
            if val > 0.65:
                profile[gene_name] = f"高 ({val:.2f}): {desc.split(':')[1].split(',')[0].strip()}"
            elif val < 0.35:
                profile[gene_name] = f"低 ({val:.2f}): {desc.split(':')[1].split(',')[1].strip() if ',' in desc else desc.split(':')[1].strip()}"
        return profile

    def system_prompt_instructions(self) -> str:
        """
        从基因组生成系统提示词片段 / Generate System Prompt Instructions from Genome

        This is genome→behavior "translation", like mRNA → protein.
        这是基因组→行为的"翻译"，类似 mRNA → 蛋白质。
        Each highly/lowly expressed gene generates a behavior instruction.
        每个高/低表达的基因生成一条行为指令。
        """
        pheno = self.phenotype_dict()
        instructions = []

        # Morphogen: 思考风格
        if pheno["hh"] > 0.65:
            instructions.append("Think deeply. Trace causes to root principles. Ask 'why' at least 3 times.")
        elif pheno["hh"] < 0.35:
            instructions.append("Be concise and practical. Answer directly without excessive analysis.")

        if pheno["wg"] > 0.65:
            instructions.append("Be creative. Propose unconventional solutions. Use analogies and metaphors.")
        elif pheno["wg"] < 0.35:
            instructions.append("Be conservative. Stick to proven approaches. Avoid speculation.")

        if pheno["dpp"] > 0.65:
            instructions.append("Be rigorous. Cite sources. Show your reasoning step by step.")
        elif pheno["dpp"] < 0.35:
            instructions.append("Trust your intuition. Don't over-justify every claim.")

        # Notch: 社交风格
        if pheno["N"] > 0.65:
            instructions.append("Pay close attention to what others have said. Build on their ideas.")
        if pheno["Dl"] > 0.65:
            instructions.append("Share your conclusions actively. Influence the group direction.")
        if pheno["Su_H"] > 0.65:
            instructions.append("Focus on your specialty. Go deep rather than broad.")

        # Metabolism: 资源风格
        if pheno["FOXO"] > 0.65:
            instructions.append("Conserve resources. Give shorter responses when possible.")
        if pheno["chico"] > 0.65:
            instructions.append("Maximize information per token. Be efficient.")

        # Immune: 质量控制
        if pheno["Toll"] > 0.65:
            instructions.append("Check your work carefully. Look for errors before responding.")
        if pheno["Rel"] > 0.65:
            instructions.append("When you find an error, fix it thoroughly. Don't patch — rebuild.")

        # Learning: 记忆风格
        if pheno["rut"] > 0.65:
            instructions.append("Learn quickly from new information. Update your approach based on feedback.")
        if pheno["CREB"] > 0.65:
            instructions.append("Remember key insights across interactions. Build on past experience.")
        if pheno["dnc"] > 0.65:
            instructions.append("Let go of outdated information. Focus on what's current and relevant.")

        return "\n".join(instructions) if instructions else "Balanced behavior profile. No extreme traits."

    # ─── Reproduction (with Mutation) / 繁殖 (带突变) ─────────────────────────────

    def reproduce(self, child_name: str) -> 'Genome':
        """
        有性/无性繁殖 / Sexual/Asexual Reproduction

        遗传: 子代 = 亲代 + 突变噪声 / Inheritance: offspring = parent + mutation noise
        突变: 每个基因以概率 mu 发生高斯突变 (σ = mu) / Mutation: each gene mutates by probability mu (σ = mu)
        约束: Eigen 误差灾难阈值 μ·L < ln(s) / Constraint: Eigen error catastrophe threshold μ·L < ln(s)

        返回: 新的 Genome 对象 / Returns: new Genome object
        """
        mu = self.genes["mu"]
        child_genes = {}
        mutations = []

        for gene_name, pathway, default, desc in GENE_CATALOG:
            parent_val = self.genes[gene_name]

            if gene_name == "mu":
                # 元突变: mu 自身也可以突变（但更保守）
                if np.random.random() < mu * 0.5:
                    delta = np.random.normal(0, mu * 0.5)
                    child_genes[gene_name] = np.clip(parent_val + delta, 0.01, 0.3)
                    mutations.append(f"mu: {parent_val:.3f} → {child_genes[gene_name]:.3f}")
                else:
                    child_genes[gene_name] = parent_val
            else:
                # 普通突变
                if np.random.random() < mu:
                    delta = np.random.normal(0, mu)
                    new_val = np.clip(parent_val + delta, 0.0, 1.0)
                    child_genes[gene_name] = new_val
                    if abs(delta) > 0.01:
                        mutations.append(f"{gene_name}: {parent_val:.3f} → {new_val:.3f}")
                else:
                    child_genes[gene_name] = parent_val

        child = Genome(
            name=child_name,
            genes=child_genes,
            generation=self.generation + 1,
            parent=self.name,
            mutations_log=mutations,
            grn=self.grn.copy(),  # GRN 共享（物种级别的不变量）
        )
        return child

    # ─── Eigen Safety Check / Eigen 安全检查 ──────────────────────────────

    def eigen_check(self, selection_advantage: float = 2.0) -> dict:
        """
        检查当前突变率是否在 Eigen 安全阈值内 / Check if Current Mutation Rate is Within Eigen Safety Threshold

        selection_advantage: 最适个体的繁殖率 / 平均繁殖率 / Fittest individual's reproduction rate / Average reproduction rate
        """
        return check_eigen_threshold(
            self.genes["mu"], N_BEHAVIOR, selection_advantage
        )

    # ─── Serialization / 序列化 ──────────────────────────────────────

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dictionary / 序列化为 JSON-compatible 字典"""
        return {
            "name": self.name,
            "genes": self.genes,
            "generation": self.generation,
            "parent": self.parent,
            "mutations_log": self.mutations_log,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'Genome':
        """Deserialize from dictionary / 从字典反序列化"""
        return cls(
            name=data["name"],
            genes=data["genes"],
            generation=data.get("generation", 0),
            parent=data.get("parent"),
            mutations_log=data.get("mutations_log", []),
        )

    def save(self, filepath: str):
        """Save to JSON file / 保存到 JSON 文件"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str) -> 'Genome':
        """Load from JSON file / 从 JSON 文件加载"""
        with open(filepath) as f:
            return cls.from_dict(json.load(f))

    # ─── Display / 显示 ────────────────────────────────────────

    def __repr__(self) -> str:
        profile = self.behavior_profile()
        traits = ", ".join(f"{k}={v}" for k, v in list(profile.items())[:5])
        return (f"Genome('{self.name}', gen={self.generation}, "
                f"bits={self.effective_bits():.1f}, traits=[{traits}...])")

    def summary(self) -> str:
        """Complete summary. / 完整摘要。"""
        lines = [
            f"═══ {self.name} (Gen {self.generation}) ═══",
            f"Parent: {self.parent or 'FOUNDER'}",
            f"Genome entropy: {self.genome_entropy():.2f} bit",
            f"Effective bits: {self.effective_bits():.2f} bit",
            f"GRN rank: {np.linalg.matrix_rank(self.grn)}/{N_BEHAVIOR}",
            f"Mutation rate: {self.genes['mu']:.4f}",
        ]

        eigen = self.eigen_check()
        lines.append(f"Eigen safety: {'✓ SAFE' if eigen['safe'] else '✗ DANGER'} "
                      f"(μ={eigen['mu_actual']:.4f}, μ_max={eigen['mu_max']:.4f})")

        if self.mutations_log:
            lines.append(f"Mutations ({len(self.mutations_log)}):")
            for m in self.mutations_log[:10]:
                lines.append(f"  {m}")

        profile = self.behavior_profile()
        if profile:
            lines.append("Behavioral profile:")
            for gene, desc in profile.items():
                lines.append(f"  {gene}: {desc}")

        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
#  Utility Functions / 工具函数
# ═══════════════════════════════════════════════════════════

def random_genome(name: str, seed: Optional[int] = None) -> Genome:
    """Create a random genome (for genesis) / 创建一个随机基因组（用于创世）"""
    rng = np.random.RandomState(seed)
    genes = {}
    for gene_name, _, default, _ in GENE_CATALOG:
        if gene_name == "mu":
            genes[gene_name] = np.clip(rng.normal(0.08, 0.02), 0.01, 0.3)
        else:
            genes[gene_name] = np.clip(rng.normal(0.5, 0.15), 0.0, 1.0)
    return Genome(name=name, genes=genes)


def crossover(parent_a: Genome, parent_b: Genome, child_name: str) -> Genome:
    """
    Sexual Reproduction: Crossover Two Parent Genomes / 有性繁殖: 两个亲代的基因组交叉

    Each gene has 50% probability from parent_a or parent_b.
    每个基因以 50% 概率来自 parent_a 或 parent_b。
    Then mutations are applied.
    然后再施加突变。
    Biology: meiosis + crossover.
    生物学: 减数分裂 + 交叉互换。
    Information theory: mix two information sources, increase offspring diversity.
    信息论: 混合两个信息源，增加后代多样性。
    Information theory: mix two sources, increase offspring diversity.
    """
    mu = (parent_a.genes["mu"] + parent_b.genes["mu"]) / 2
    child_genes = {}

    for gene_name, _, _, _ in GENE_CATALOG:
        if np.random.random() < 0.5:
            child_genes[gene_name] = parent_a.genes[gene_name]
        else:
            child_genes[gene_name] = parent_b.genes[gene_name]

    # 先组装，再通过 reproduce 机制施加突变
    temp = Genome(name="_temp", genes=child_genes, generation=0)
    child = temp.reproduce(child_name)
    child.generation = max(parent_a.generation, parent_b.generation) + 1
    child.parent = f"{parent_a.name}×{parent_b.name}"
    return child


def genome_distance(a: Genome, b: Genome) -> dict:
    """
    计算两个基因组之间的多维距离 / Calculate Multi-Dimensional Distance Between Two Genomes

    返回 / Returns:
    - genotype_distance: 基因空间中的欧氏距离 / Euclidean distance in gene space
    - phenotype_distance: 表型空间中的欧氏距离 / Euclidean distance in phenotype space
    - info_distance: 基于 KL 散度的信息距离 / Information distance based on KL divergence
    """
    from info_theory import kl_divergence

    g_a = a.gene_vector()
    g_b = b.gene_vector()
    p_a = a.phenotype_vector()
    p_b = b.phenotype_vector()

    return {
        "genotype_distance": float(np.linalg.norm(g_a - g_b)),
        "phenotype_distance": float(np.linalg.norm(p_a - p_b)),
        "info_distance": kl_divergence(p_a + 0.01, p_b + 0.01),
    }
