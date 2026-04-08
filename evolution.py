"""
进化引擎 — Price 方程 + Eigen 阈值 / Evolution Engine — Price Equation + Eigen Threshold
====================================
Evolution is not a hypothesis, it's a mathematical identity.
进化不是假说,是数学恒等式。

Price 方程: Δz̄ = Cov(w,z)/w̄ + E(w·Δz)/w̄ / Price Equation:
  第一项: 选择 (适应度和性状的协方差) / First term: selection (covariance of fitness and trait)
  第二项: 传递偏差 (突变) / Second term: transmission bias (mutation)
如果 Cov(w,z) > 0 → 性状均值向高适应度方向移动。
If Cov(w,z) > 0 → trait mean moves toward high fitness direction.
这是恒等式,不是模型。
This is an identity, not a model.

Eigen 阈值: μ·L < ln(s) / Eigen Threshold:
  If mutation rate too high → genome information drowned by noise → evolution collapse
  如果突变率太高 → 基因组信息被噪声淹没 → 进化崩溃。

Fisher's Fundamental Theorem: dw̄/dt = Var(w) / Fisher 基本定理:
  Larger fitness variance → faster evolution / 适应度方差越大 → 进化越快
  Var(w) = 0 → evolution stalls (everyone equally fit) / Var(w) = 0 → 进化停滞 (每个人一样好)

Sources / 出处:
- Price (1970): Δz̄ = Cov(w,z)/w̄
- Eigen (1971): Error Catastrophe / 误差灾难
- Fisher (1930): Fundamental Theorem of Natural Selection / 自然选择的基本定理
"""

import numpy as np
import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from info_theory import (
    price_equation, check_eigen_threshold, shannon_entropy,
    mutual_information, effective_information
)
from genome import Genome, genome_distance, N_BEHAVIOR
from agent import Agent
from colony import Colony


# ═══════════════════════════════════════════════════════════
#  Evolution Statistics / 进化统计
# ═══════════════════════════════════════════════════════════

@dataclass
class GenerationStats:
    """Statistics for one generation. / 一代的统计数据。"""
    generation: int
    population: int
    mean_fitness: float
    fitness_variance: float
    mean_genome: np.ndarray
    genome_diversity: float     # Average distance between genomes / 基因组间的平均距离
    role_entropy: float
    connectivity: float
    births: int
    deaths: int
    price_selection: float      # Selection term of Price equation / Price 方程的选择项
    eigen_safe: bool            # Whether Eigen threshold is safe / Eigen 阈值是否安全
    emergence: bool             # Whether causal emergence detected / 是否检测到因果涌现


def compute_generation_stats(colony: Colony, gen: int) -> GenerationStats:
    """Calculate complete statistics for one generation. / 计算一代的完整统计。"""
    alive = colony.alive_agents
    if not alive:
        return GenerationStats(
            generation=gen, population=0, mean_fitness=0,
            fitness_variance=0, mean_genome=np.zeros(N_BEHAVIOR),
            genome_diversity=0, role_entropy=0, connectivity=0,
            births=0, deaths=0, price_selection=0,
            eigen_safe=True, emergence=False,
        )

    # 适应度
    fitnesses = np.array([
        a.fitness_history[-1] if a.fitness_history else 0
        for a in alive
    ])

    # 基因组
    genomes = np.array([a.genome.gene_vector() for a in alive])
    mean_genome = np.mean(genomes, axis=0)

    # 基因组多样性 (平均两两距离)
    diversity = 0.0
    n = len(alive)
    if n > 1:
        for i in range(n):
            for j in range(i + 1, n):
                diversity += np.linalg.norm(genomes[i] - genomes[j])
        diversity /= (n * (n - 1) / 2)

    # Price 方程 (对第一个基因维度)
    if n > 1 and np.var(fitnesses) > 0:
        price = price_equation(fitnesses, genomes[:, 0])
        selection = price["selection"]
    else:
        selection = 0.0

    # Eigen 检查 (用群落平均突变率)
    mean_mu = np.mean([a.genome.genes["mu"] for a in alive])
    mean_advantage = float(np.max(fitnesses) / max(np.mean(fitnesses), 1e-6))
    eigen = check_eigen_threshold(mean_mu, N_BEHAVIOR, max(mean_advantage, 1.01))

    # 涌现检测
    emergence_result = colony.detect_emergence()

    return GenerationStats(
        generation=gen,
        population=n,
        mean_fitness=float(np.mean(fitnesses)),
        fitness_variance=float(np.var(fitnesses)),
        mean_genome=mean_genome,
        genome_diversity=diversity,
        role_entropy=colony.role_entropy(),
        connectivity=colony.algebraic_connectivity(),
        births=sum(1 for e in colony.chronicle
                   if e.get("tick", 0) == colony.tick_count
                   and "BIRTH" in e.get("message", "")),
        deaths=sum(1 for e in colony.chronicle
                   if e.get("tick", 0) == colony.tick_count
                   and "DEATH" in e.get("message", "")),
        price_selection=selection,
        eigen_safe=eigen["safe"],
        emergence=emergence_result.get("emergence", False),
    )


# ═══════════════════════════════════════════════════════════
#  Evolution Engine / 进化引擎
# ═══════════════════════════════════════════════════════════

class EvolutionEngine:
    """
    进化引擎: 运行多代进化实验 / Evolution Engine: Run Multi-Generation Evolution Experiments

    每一代 / Each generation:
    1. 给群落分配任务 (代谢) / Assign tasks to colony (metabolism)
    2. 统计适应度 / Calculate fitness
    3. Price 方程分析选择方向 / Price equation analyzes selection direction
    4. Eigen 阈值检查 / Eigen threshold check
    5. 自然繁殖/死亡 (由 agent 自行决定) / Natural reproduction/death (agent's decision)
    6. 记录历史 / Record history
    """

    def __init__(self, colony: Colony,
                 task_generator=None):
        self.colony = colony
        self.task_generator = task_generator or self._default_tasks
        self.history: List[GenerationStats] = []
        self.generation = 0

    def _default_tasks(self) -> List[str]:
        """Default task generator: mix of different task types. / 默认任务生成器: 混合不同类型的任务。"""
        tasks = [
            "Analyze the structure of self-organizing systems",
            "Design a novel communication protocol",
            "Find and fix errors in the current approach",
            "Explore creative solutions to the coordination problem",
            "Summarize the current state of knowledge",
            "Build a minimal viable implementation",
            "Optimize resource usage in the system",
            "Investigate emergent behaviors in the network",
        ]
        np.random.shuffle(tasks)
        return tasks[:3]  # 3 tasks per generation / 每代 3 个任务

    def run_generation(self, executor=None) -> GenerationStats:
        """Run one generation. / 运行一代。"""
        self.generation += 1
        tasks = self.task_generator()

        for task in tasks:
            self.colony.metabolize(task, executor)

        stats = compute_generation_stats(self.colony, self.generation)
        self.history.append(stats)

        return stats

    def run(self, generations: int, executor=None,
            verbose: bool = True) -> List[GenerationStats]:
        """
        运行多代进化 / Run Multi-Generation Evolution

        返回完整的进化历史。/ Returns complete evolution history.
        """
        for gen in range(generations):
            stats = self.run_generation(executor)

            if verbose and (gen % max(1, generations // 10) == 0 or gen == generations - 1):
                print(f"Gen {stats.generation:4d} | "
                      f"Pop: {stats.population:2d} | "
                      f"Fitness: {stats.mean_fitness:.3f} ± {stats.fitness_variance:.3f} | "
                      f"Diversity: {stats.genome_diversity:.3f} | "
                      f"λ₂: {stats.connectivity:.4f} | "
                      f"Eigen: {'✓' if stats.eigen_safe else '✗'} | "
                      f"Emergence: {'✓' if stats.emergence else '·'}")

            # 灭绝检查
            if stats.population == 0:
                if verbose:
                    print(f"\n⚠ EXTINCTION at generation {stats.generation}")
                break

        return self.history

    # ─── Analysis / 分析 ────────────────────────────────────────

    def price_analysis(self) -> dict:
        """
        用 Price 方程分析进化趋势 / Analyze Evolution Trends Using Price Equation

        对每个基因维度计算 Cov(w, z) / Calculate Cov(w, z) for each gene dimension:
        - Cov > 0: 该基因被选择增加 / Cov > 0: gene being selected to increase
        - Cov < 0: 该基因被选择减少 / Cov < 0: gene being selected to decrease
        - Cov ≈ 0: 该基因对选择中性 / Cov ≈ 0: gene neutral to selection
        """
        alive = self.colony.alive_agents
        if len(alive) < 2:
            return {"error": "Need at least 2 agents"}

        fitnesses = np.array([
            a.fitness_history[-1] if a.fitness_history else 0
            for a in alive
        ])

        results = {}
        from genome import BEHAVIOR_GENES
        for i, gene_name in enumerate(BEHAVIOR_GENES):
            traits = np.array([a.genome.genes[gene_name] for a in alive])
            price = price_equation(fitnesses, traits)
            results[gene_name] = {
                "selection": price["selection"],
                "cov": price["cov_fitness_trait"],
                "trait_mean": float(np.mean(traits)),
                "trait_var": price["trait_variance"],
            }

        # 排序: 选择压力最大的基因在前
        sorted_genes = sorted(results.items(),
                              key=lambda x: abs(x[1]["selection"]),
                              reverse=True)
        return {
            "genes": dict(sorted_genes),
            "mean_fitness": float(np.mean(fitnesses)),
            "fitness_var": float(np.var(fitnesses)),
            "fisher_rate": float(np.var(fitnesses)),  # Fisher 基本定理
        }

    def eigen_analysis(self) -> dict:
        """
        Eigen 误差灾难分析 / Eigen Error Catastrophe Analysis

        检查每个 agent 的突变率是否在安全范围内。
        Check if each agent's mutation rate is within safe range.
        """
        alive = self.colony.alive_agents
        if not alive:
            return {"error": "No alive agents"}

        results = {}
        for agent in alive:
            eigen = agent.genome.eigen_check()
            results[agent.genome.name] = eigen

        mean_mu = np.mean([a.genome.genes["mu"] for a in alive])
        return {
            "agents": results,
            "mean_mutation_rate": mean_mu,
            "population_safe": all(r["safe"] for r in results.values()),
        }

    def diversity_trend(self) -> List[float]:
        """Genome diversity trend over time. / 基因组多样性随时间的变化。"""
        return [h.genome_diversity for h in self.history]

    def fitness_trend(self) -> List[float]:
        """Average fitness trend over time. / 平均适应度随时间的变化。"""
        return [h.mean_fitness for h in self.history]

    def population_trend(self) -> List[int]:
        """Population size trend over time. / 种群大小随时间的变化。"""
        return [h.population for h in self.history]

    # ─── Report / 报告 ────────────────────────────────────────

    def report(self) -> str:
        """Generate complete evolution report. / 生成完整的进化报告。"""
        if not self.history:
            return "No evolution data yet."

        lines = [
            "═══════════════════════════════════════",
            "  EVOLUTION REPORT",
            "═══════════════════════════════════════",
            f"Generations: {len(self.history)}",
            f"Final population: {self.history[-1].population}",
            f"Peak population: {max(h.population for h in self.history)}",
            "",
        ]

        # 适应度趋势
        if len(self.history) > 1:
            first_fit = self.history[0].mean_fitness
            last_fit = self.history[-1].mean_fitness
            lines.append(f"Fitness: {first_fit:.3f} → {last_fit:.3f} "
                         f"(Δ = {last_fit - first_fit:+.3f})")
        else:
            lines.append(f"Fitness: {self.history[0].mean_fitness:.3f}")

        # 多样性趋势
        if len(self.history) > 1:
            first_div = self.history[0].genome_diversity
            last_div = self.history[-1].genome_diversity
            lines.append(f"Diversity: {first_div:.3f} → {last_div:.3f}")

        # Eigen 安全
        unsafe_gens = sum(1 for h in self.history if not h.eigen_safe)
        lines.append(f"Eigen safety violations: {unsafe_gens}/{len(self.history)}")

        # 涌现事件
        emergence_gens = [h.generation for h in self.history if h.emergence]
        if emergence_gens:
            lines.append(f"Emergence detected at generations: {emergence_gens}")
        else:
            lines.append("No causal emergence detected.")

        # Price 分析
        price = self.price_analysis()
        if "genes" in price:
            lines.append("\nTop 5 genes under selection:")
            for gene, info in list(price["genes"].items())[:5]:
                direction = "↑" if info["selection"] > 0 else "↓"
                lines.append(f"  {gene}: {direction} "
                             f"(selection={info['selection']:.4f}, "
                             f"mean={info['trait_mean']:.3f})")

        # Fisher 基本定理
        lines.append(f"\nFisher's fundamental theorem:")
        lines.append(f"  Current Var(w) = {price.get('fitness_var', 0):.4f}")
        lines.append(f"  → Evolution rate ∝ {price.get('fisher_rate', 0):.4f}")

        return "\n".join(lines)

    # ─── Save / 保存 ────────────────────────────────────────

    def save_history(self, filepath: str):
        """Save evolution history to JSON. / 保存进化历史到 JSON。"""
        data = []
        for h in self.history:
            data.append({
                "generation": h.generation,
                "population": h.population,
                "mean_fitness": h.mean_fitness,
                "fitness_variance": h.fitness_variance,
                "genome_diversity": h.genome_diversity,
                "role_entropy": h.role_entropy,
                "connectivity": h.connectivity,
                "births": h.births,
                "deaths": h.deaths,
                "price_selection": h.price_selection,
                "eigen_safe": bool(h.eigen_safe),
                "emergence": bool(h.emergence),
            })
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
