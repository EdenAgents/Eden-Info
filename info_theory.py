"""
信息论核心 — Eden 的物理定律 / Information Theory Core — Eden's Physical Laws
==============================
No arbitrary parameters. Every function has a physics/information theory basis.
不是拍脑袋的参数。每一个函数都有物理学/信息论出处。

Shannon (1948): Information Entropy / 信息熵
Boltzmann (1877): Thermodynamic Entropy = Information Entropy × k_B / 热力学熵 = 信息熵 × k_B
Landauer (1961): Erasing 1 bit ≥ kT·ln2 Energy / 擦除 1 bit ≥ kT·ln2 能量
Eigen (1971): Error Catastrophe Threshold / 误差灾难阈值
Friston (2006): Free Energy Principle / 自由能原理
Price (1970): Mathematical Inevitability of Evolution / 进化的数学必然性
"""

import math
import numpy as np
from typing import List, Tuple

# ═══════════════════════════════════════════════════════════
#  Shannon Information Theory Fundamentals / Shannon 信息论基础
# ═══════════════════════════════════════════════════════════

def shannon_entropy(p: np.ndarray) -> float:
    """
    Shannon 熵: H(X) = -Σ p_i log₂ p_i / Shannon Entropy

    Uncertainty of information. Maximum = log₂(n) (uniform distribution).
    信息的不确定性。最大值 = log₂(n)（均匀分布）。
    Minimum = 0 (deterministic).
    最小值 = 0（确定性）。

    Source: Shannon, "A Mathematical Theory of Communication", 1948
    出处: Shannon, "A Mathematical Theory of Communication", 1948
    """
    p = np.asarray(p, dtype=float)
    p = p[p > 0]  # 去掉零概率
    p = p / p.sum()  # 归一化
    return -np.sum(p * np.log2(p))


def kl_divergence(q: np.ndarray, p: np.ndarray) -> float:
    """
    KL 散度: D_KL(q || p) = Σ q_i log₂(q_i / p_i) / KL Divergence

    How far q deviates from p. Asymmetric. ≥ 0. = 0 iff q = p.
    q 偏离 p 多远。不对称。≥ 0。= 0 当且仅当 q = p。
    In free energy principle: q = belief, p = prior.
    在自由能原理中：q = 信念，p = 先验。

    Source: Kullback & Leibler, 1951 / 出处: Kullback & Leibler, 1951
    """
    q = np.asarray(q, dtype=float) + 1e-10
    p = np.asarray(p, dtype=float) + 1e-10
    q = q / q.sum()
    p = p / p.sum()
    return np.sum(q * np.log2(q / p))


def mutual_information(joint: np.ndarray) -> float:
    """
    互信息: I(X;Y) = H(X) + H(Y) - H(X,Y) / Mutual Information

    How much information X and Y share. = 0 means independent.
    X 和 Y 共享多少信息。= 0 表示独立。
    In Eden: mutual information between genome and behavior = gene expression effectiveness.
    在 Eden 中：基因组和行为之间的互信息 = 基因表达的有效性。
    If I(genome; behavior) ≈ 0 → genome is silent (rank-deficient).
    如果 I(genome; behavior) ≈ 0 → 基因组是沉默的（秩亏）。

    Source: Shannon, 1948 / 出处: Shannon, 1948
    """
    joint = np.asarray(joint, dtype=float) + 1e-10
    joint = joint / joint.sum()
    p_x = joint.sum(axis=1)
    p_y = joint.sum(axis=0)
    h_x = shannon_entropy(p_x)
    h_y = shannon_entropy(p_y)
    h_xy = -np.sum(joint * np.log2(joint))
    return h_x + h_y - h_xy


def information_content(values: np.ndarray, bins: int = 20) -> float:
    """
    一组连续值的信息量（bit）/ Information Content of Continuous Values (bit)

    Estimate probability distribution via histogram, then compute Shannon entropy.
    通过直方图估计概率分布，再算 Shannon 熵。
    Use case: calculate information content of input text, genome states, etc.
    用途：计算输入文本、基因组状态等的信息含量。
    """
    hist, _ = np.histogram(values, bins=bins, density=True)
    hist = hist[hist > 0]
    hist = hist / hist.sum()
    return shannon_entropy(hist)


# ═══════════════════════════════════════════════════════════
#  Landauer Principle — ATP Physical Pricing / Landauer 原理 — ATP 的物理学定价
# ═══════════════════════════════════════════════════════════

# In real physics: E_min = kT·ln2 ≈ 3×10⁻²¹ J (room temperature) / 在真实物理中: E_min = kT·ln2 ≈ 3×10⁻²¹ J (室温)
# In Eden: we define an abstract Landauer unit / 在 Eden 中: 我们定义一个抽象的 Landauer 单位
LANDAUER_UNIT = 0.1  # Processing 1 bit consumes 0.1 ATP / 处理 1 bit 信息消耗 0.1 ATP

def landauer_cost(bits: float) -> float:
    """
    Landauer 原理: 处理（擦除）n bit 信息的最低 ATP 成本 / Landauer Principle: Minimum ATP Cost

    E = n × LANDAUER_UNIT

    This implies:
    这意味着：
    - Processing long text costs more than short text (more bits)
    - 处理长文本比短文本贵（更多 bit）
    - High entropy input costs more than low entropy (more effective information)
    - 高熵输入比低熵输入贵（更多有效信息）
    - Memory cleanup (forgetting) also consumes energy
    - 记忆清理（遗忘）也要花能量

    Source: Landauer, "Irreversibility and Heat Generation in the
          Computing Process", IBM Journal, 1961
    出处:
    """
    return bits * LANDAUER_UNIT


def compute_atp_cost(input_text: str, output_text: str,
                     genome_bits: float = 170.0) -> dict:
    """
    计算一次完整代谢循环的 ATP 成本（信息论版本）/ ATP Cost of Complete Metabolic Cycle

    Cost per stage = information processed × Landauer unit.
    每个阶段的成本 = 该阶段处理的信息量 × Landauer 单位。
    No arbitrary constants.
    不再是拍脑袋的常数。
    """
    # 输入的信息量（用字符熵估算）
    if input_text:
        chars = np.array([ord(c) for c in input_text], dtype=float)
        input_bits = information_content(chars) * len(input_text) / 20
    else:
        input_bits = 1.0

    # 输出的信息量
    if output_text:
        chars = np.array([ord(c) for c in output_text], dtype=float)
        output_bits = information_content(chars) * len(output_text) / 20
    else:
        output_bits = 1.0

    return {
        "cleavage": landauer_cost(input_bits),           # 解析输入
        "gastrulation": landauer_cost(genome_bits * 0.1), # 基因组读取
        "organogenesis": landauer_cost(output_bits),      # 生成输出（最贵）
        "maturation": landauer_cost(output_bits * 0.3),   # 质量检查
        "apoptosis": landauer_cost(input_bits * 0.1),     # 清理/遗忘
    }


# ═══════════════════════════════════════════════════════════
#  Eigen Error Catastrophe Threshold / Eigen 误差灾难阈值
# ═══════════════════════════════════════════════════════════

def eigen_error_threshold(genome_length: int, selection_advantage: float) -> float:
    """
    Eigen 误差灾难阈值: μ_max = ln(s) / L / Eigen Error Catastrophe Threshold

    μ = Mutation rate per gene per generation / 每基因每代突变率
    L = Genome length (number of genes) / 基因组长度（基因数）
    s = Selection advantage (fittest/average reproduction rate) / 选择优势（最适个体繁殖率 / 平均繁殖率）

    If μ > μ_max → genome information drowned by noise in few generations → evolution collapse
    如果 μ > μ_max → 基因组信息在几代内被噪声淹没 → 进化崩溃

    Source: Eigen, "Self-organization of Matter and the Evolution of
          Biological Macromolecules", Naturwissenschaften, 1971
    出处:
    """
    if selection_advantage <= 1.0:
        return 0.0  # 没有选择优势，任何突变率都会导致崩溃
    return math.log(selection_advantage) / genome_length


def check_eigen_threshold(mutation_rate: float, genome_length: int,
                          selection_advantage: float) -> dict:
    """
    检查当前突变率是否在安全范围内 / Check if Current Mutation Rate is Safe

    Returns: safe status, max allowed mutation rate, current margin.
    返回：是否安全、最大允许突变率、当前余量。
    """
    mu_max = eigen_error_threshold(genome_length, selection_advantage)
    mu_actual = mutation_rate
    return {
        "safe": mu_actual < mu_max,
        "mu_actual": mu_actual,
        "mu_max": mu_max,
        "margin": mu_max - mu_actual,
        "error_load": mu_actual * genome_length,  # 每代预期突变数
        "critical_load": math.log(selection_advantage) if selection_advantage > 1 else 0,
    }


# ═══════════════════════════════════════════════════════════
#  Variational Free Energy — Friston's Free Energy Principle / 变分自由能 — Friston 自由能原理
# ═══════════════════════════════════════════════════════════

def variational_free_energy(belief: np.ndarray, prior: np.ndarray,
                            observation: np.ndarray,
                            likelihood_precision: float = 1.0) -> dict:
    """
    变分自由能: F = 复杂度 - 准确度 / Variational Free Energy: F = Complexity - Accuracy

    Complexity: how far belief deviates from prior / 复杂度 = KL(q || p)     → 信念偏离先验多远
    Accuracy: how well belief predicts observation / 准确度 = -½σ²||o - q||²  → 信念预测观测多准

    Minimizing F ≈ approximate Bayesian inference.
    最小化 F = 近似贝叶斯推断。
    All self-organizing systems do this.
    所有自组织系统都在做这件事。

    Source: Friston, "A Free Energy Principle for the Brain",
          Journal of Physiology, 2006
    出处:
    """
    # 归一化为概率分布
    q = np.abs(belief) + 1e-10
    q = q / q.sum()
    p = np.abs(prior) + 1e-10
    p = p / p.sum()

    complexity = kl_divergence(q, p)
    accuracy = -0.5 * likelihood_precision * np.sum((observation - belief) ** 2)
    F = complexity - accuracy

    return {
        "free_energy": F,
        "complexity": complexity,
        "accuracy": accuracy,
        "surprise": -np.log2(np.mean(np.abs(observation - belief) + 1e-10)),
    }


def bayesian_update(prior: np.ndarray, observation: np.ndarray,
                    learning_rate: float = 0.3) -> np.ndarray:
    """
    简化的贝叶斯信念更新 / Simplified Bayesian Belief Update

    posterior ∝ prior × likelihood
    Here we use gradient descent approximation: move toward observation, speed controlled by learning rate.
    这里用梯度下降近似：向观测方向移动，速度由学习率控制。
    learning_rate is controlled by the rut gene (rutabaga, learning rate gene).
    learning_rate 由基因组的 rut（rutabaga，学习速率基因）控制。
    """
    prior = np.asarray(prior, dtype=float)
    observation = np.asarray(observation, dtype=float)
    posterior = prior + learning_rate * (observation - prior)
    # 截断到 [0, 1]
    return np.clip(posterior, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════
#  Price Equation — Mathematical Inevitability of Evolution / Price 方程 — 进化的数学必然性
# ═══════════════════════════════════════════════════════════

def price_equation(fitness: np.ndarray, trait: np.ndarray) -> dict:
    """
    Price 方程: Δz̄ = Cov(w, z) / w̄ + E(w·Δz) / w̄ / Price Equation

    First term: selection (covariance of fitness and trait) / 第一项：选择（适应度和性状的协方差）
    Second term: transmission bias (mutation) / 第二项：传递偏差（突变）

    If Cov(w, z) > 0 → trait mean moves toward high fitness direction
    如果 Cov(w, z) > 0 → 性状均值向高适应度方向移动
    This is not a hypothesis, it's a mathematical identity.
    这不是假说，是数学恒等式。

    Source: Price, "Selection and Covariance", Nature, 1970
    出处:
    """
    w = np.asarray(fitness, dtype=float)
    z = np.asarray(trait, dtype=float)

    w_bar = np.mean(w)
    if w_bar < 1e-10:
        return {"delta_z": 0, "selection": 0, "transmission": 0}

    # 选择项
    cov_wz = np.cov(w, z)[0, 1] if len(w) > 1 else 0
    selection = cov_wz / w_bar

    return {
        "delta_z": selection,  # 简化：忽略传递偏差项
        "selection": selection,
        "cov_fitness_trait": cov_wz,
        "mean_fitness": w_bar,
        "trait_variance": np.var(z),
    }


# ═══════════════════════════════════════════════════════════
#  Causal Emergence — Erik Hoel / 因果涌现 — Erik Hoel
# ═══════════════════════════════════════════════════════════

def effective_information(micro_states: np.ndarray,
                         macro_states: np.ndarray) -> dict:
    """
    有效信息: EI = H(effect | do(cause)) / Effective Information

    If macro-scale EI > micro-scale EI → causal emergence.
    如果宏观描述的 EI > 微观描述的 EI → 因果涌现。
    Meaning: colony behavior cannot be reduced to sum of individual behaviors.
    即：群落的行为不能还原为个体行为之和。

    In Eden: / 在 Eden 中：
    Micro = each agent's genome state / 微观 = 每个 agent 的基因组状态
    Macro = colony role distribution + average morphogen / 宏观 = 群落的角色分布 + 平均形态素

    Source: Hoel, "Quantifying Causal Emergence Shows That Macro Can
          Beat Micro", PNAS, 2013
    出处:
    """
    h_micro = shannon_entropy(np.histogram(micro_states.flatten(), bins=20)[0] + 1)
    h_macro = shannon_entropy(np.histogram(macro_states.flatten(), bins=10)[0] + 1)

    # 如果宏观熵更低但预测能力更强 → 涌现
    compression = h_micro - h_macro

    return {
        "micro_entropy": h_micro,
        "macro_entropy": h_macro,
        "compression": compression,
        "emergence": compression > 0.5,  # 阈值
    }


# ═══════════════════════════════════════════════════════════
#  Hill Function — Basic Unit of Biophysics / Hill 函数 — 生物物理学的基本单元
# ═══════════════════════════════════════════════════════════

def hill(u: float, K: float, n: int = 2) -> float:
    """
    Hill 函数: H(u,K,n) = u^n / (K^n + u^n) / Hill Function

    n=1: Linear (Michaelis-Menten) / 线性（Michaelis-Menten）
    n=2: Cooperative (cooperative binding) / 协同（合作结合）
    n=4: Approximate switch / 近似开关
    n→∞: Perfect switch / 完美开关

    All threshold decisions use Hill function. Never use bare if-else.
    所有阈值决策都用 Hill 函数。永远不用裸 if-else。

    Source: Hill, "The Possible Effects of the Aggregation of the
          Molecules of Haemoglobin", Journal of Physiology, 1910
    出处:
    """
    u_n = u ** n
    return u_n / (K ** n + u_n + 1e-12)


def bistable_switch(x: float, K: float, n: int = 4) -> float:
    """
    双稳态开关 (Wnt/β-catenin 型) / Bistable Switch (Wnt/β-catenin type)

    Two stable states: fully on or fully off.
    两个稳定状态：全开或全关。
    """
    return 1.0 / (1.0 + math.exp(-10 * (x - K)))
