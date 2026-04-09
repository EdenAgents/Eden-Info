#!/usr/bin/env python3
"""
Eden-Info: 信息论与人工生命
============================
一个可以立刻跑的人工生命系统。

运行方式:
    python main.py              # 默认: 10 代进化
    python main.py --gen 50     # 50 代进化
    python main.py --demo       # 演示所有功能
    python main.py --analyze    # 只分析, 不运行

裕涵, 如果你在看这个:
- 先跑 python main.py --demo 看看效果
- 然后读 info_theory.py 的注释, 每个函数都有物理出处
- 最后读 genome.py 理解为什么需要基因组 (不是设计偏好, 是数学必然)

依赖: pip install numpy
"""

import argparse
import json
import os
import sys
import time
import numpy as np

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ╔══════════════════════════════════════════════════════════════╗
# ║         🔑  API 配置 — 裕涵在这里填写你的密钥               ║
# ╠══════════════════════════════════════════════════════════════╣
#
#  第一步: 把 MODE 改成你想用的后端 (去掉引号里的内容, 重新填)
#
#    "simulated"  — 不需要 API, 纯数学模拟 (默认, 先跑这个)
#    "openai"     — 用 OpenAI GPT
#    "anthropic"  — 用 Anthropic Claude
#    "ollama"     — 本地 Ollama (不需要 API Key)

MODE = "simulated"      # ← 改这里

# ── 如果选了 "openai" ──────────────────────────────────────────
OPENAI_API_KEY  = ""                # ← 填在这里: "sk-..."
OPENAI_MODEL    = "gpt-4o-mini"    # 可选: "gpt-4o", "gpt-3.5-turbo"
OPENAI_BASE_URL = "https://api.openai.com/v1"  # 第三方兼容 API 改这里

# ── 如果选了 "anthropic" ───────────────────────────────────────
ANTHROPIC_API_KEY = ""                           # ← 填在这里: "sk-ant-..."
ANTHROPIC_MODEL   = "claude-haiku-4-5-20251001"  # 可选: "claude-sonnet-4-6"

# ── 如果选了 "ollama" ──────────────────────────────────────────
OLLAMA_MODEL = "llama3.2:3b"   # 你已经 pull 下来的模型名

# ╚══════════════════════════════════════════════════════════════╝

from ribosome import build_executor
from info_theory import (
    shannon_entropy, kl_divergence, mutual_information,
    landauer_cost, compute_atp_cost, eigen_error_threshold,
    check_eigen_threshold, variational_free_energy,
    price_equation, effective_information, hill
)
from genome import Genome, random_genome, crossover, genome_distance, GRN_MATRIX, N_BEHAVIOR
from agent import Agent, Phase
from colony import Colony, Role
from evolution import EvolutionEngine, compute_generation_stats


def demo_info_theory():
    """演示信息论基础。"""
    print("\n" + "=" * 60)
    print("  1. 信息论基础 (Shannon, Landauer, Eigen)")
    print("=" * 60)

    # Shannon 熵
    uniform = np.ones(8) / 8
    biased = np.array([0.9, 0.05, 0.02, 0.01, 0.01, 0.005, 0.003, 0.002])
    print(f"\nShannon 熵:")
    print(f"  均匀分布 (8 类): {shannon_entropy(uniform):.2f} bit (最大 = {np.log2(8):.2f})")
    print(f"  偏斜分布:        {shannon_entropy(biased):.2f} bit (信息量低 = 更可预测)")

    # Landauer
    print(f"\nLandauer 定价 (处理信息的最低能量成本):")
    print(f"  处理 1 bit:    {landauer_cost(1):.2f} ATP")
    print(f"  处理 100 bit:  {landauer_cost(100):.2f} ATP")
    print(f"  处理 1000 bit: {landauer_cost(1000):.2f} ATP")

    # ATP 成本
    cost = compute_atp_cost("What is the meaning of life?", "42", genome_bits=170)
    print(f"\nATP 成本分解 (一次完整代谢):")
    for phase, atp in cost.items():
        print(f"  {phase:15s}: {atp:.3f} ATP")
    print(f"  {'总计':15s}: {sum(cost.values()):.3f} ATP")

    # Eigen 阈值
    print(f"\nEigen 误差灾难阈值:")
    for L in [10, 25, 100]:
        for s in [2.0, 5.0, 10.0]:
            mu_max = eigen_error_threshold(L, s)
            print(f"  L={L:3d}, s={s:.1f}: μ_max = {mu_max:.4f} "
                  f"(每代最多 {mu_max * L:.2f} 个突变)")


def demo_genome():
    """演示基因组系统。"""
    print("\n" + "=" * 60)
    print("  2. 基因组系统 (满秩遗传)")
    print("=" * 60)

    # 创建 Eve
    eve = random_genome("Eve", seed=42)
    print(f"\n{eve.summary()}")

    # GRN 矩阵满秩证明
    rank = np.linalg.matrix_rank(GRN_MATRIX)
    eigenvalues = np.sort(np.abs(np.linalg.eigvals(GRN_MATRIX)))
    print(f"\nGRN 矩阵:")
    print(f"  维度: {GRN_MATRIX.shape}")
    print(f"  秩: {rank}/{N_BEHAVIOR} {'✓ 满秩' if rank == N_BEHAVIOR else '✗ 秩亏!'}")
    print(f"  最小特征值: {eigenvalues[0]:.4f} (> 0 = 所有维度都被保留)")
    print(f"  条件数: {eigenvalues[-1]/eigenvalues[0]:.2f}")

    # 繁殖
    print(f"\n=== 繁殖 ===")
    child = eve.reproduce("Eve.g1")
    print(f"子代: {child.name}, 突变: {len(child.mutations_log)}")
    for m in child.mutations_log:
        print(f"  {m}")

    # 表型距离
    dist = genome_distance(eve, child)
    print(f"\n亲子距离:")
    print(f"  基因型: {dist['genotype_distance']:.4f}")
    print(f"  表型:   {dist['phenotype_distance']:.4f}")
    print(f"  信息:   {dist['info_distance']:.4f} bit")
    print(f"  表型距离 > 0 → 选择可以区分亲子 ✓")

    # 有性繁殖
    adam = random_genome("Adam", seed=123)
    offspring = crossover(eve, adam, "Cain")
    print(f"\n有性繁殖: {eve.name} × {adam.name} → {offspring.name}")
    print(f"  基因组来自两个亲本的混合 + 突变")
    dist_e = genome_distance(eve, offspring)
    dist_a = genome_distance(adam, offspring)
    print(f"  与 Eve 的距离: {dist_e['phenotype_distance']:.4f}")
    print(f"  与 Adam 的距离: {dist_a['phenotype_distance']:.4f}")


def demo_agent():
    """演示 Agent 的五大操作。"""
    print("\n" + "=" * 60)
    print("  3. Agent 五大操作 (图上的信息流)")
    print("=" * 60)

    workspace = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace")
    os.makedirs(workspace, exist_ok=True)

    eve_genome = random_genome("Eve", seed=42)
    eve = Agent(eve_genome, work_dir=workspace)
    print(f"\n{eve.summary()}")

    # 操作 1: 写文件 (传授经验)
    print(f"\n--- 操作 5: 写文件 (agent → ECM) ---")
    knowledge = "Evolution is a mathematical certainty, not a hypothesis. Price equation: Δz̄ = Cov(w,z)/w̄"
    filepath = os.path.join(workspace, "knowledge.txt")
    result = eve.write_file(filepath, knowledge)
    print(f"  写入: {result}")

    # 操作 2: 读文件 (学习)
    print(f"\n--- 操作 1: 读文件 (ECM → agent) ---")
    result = eve.read_file(filepath)
    print(f"  读取: bits={result.get('bits_absorbed', 0):.2f}, "
          f"cost={result.get('atp_cost', 0):.3f} ATP")

    # 操作 3: 执行任务 (如果配置了 API Key, 会调用真实 LLM)
    executor = _get_executor()
    print(f"\n--- 操作 2: 执行任务 (world → agent → world) ---")
    if executor:
        print(f"  🔌 核糖体: {MODE} 模式 (调用真实 LLM)")
    else:
        print(f"  🔌 核糖体: simulated 模式 (纯数学模拟)")
    for i, task in enumerate([
        "Analyze the structure of DNA",
        "Design a self-replicating system",
        "Find errors in the current architecture",
    ]):
        result = eve.execute_task(task, executor=executor)
        print(f"  Task {i+1}: fitness={result.get('fitness', 0):.3f}, "
              f"cost={result.get('total_cost', 0):.3f}, "
              f"atp={eve.atp.current:.1f}")
        if executor and result.get("output"):
            print(f"  LLM output: {str(result['output'])[:120]}...")

    # 操作 4: 自我了结决策
    print(f"\n--- 操作 3: 自我了结决策 ---")
    should, reason = eve.should_die()
    print(f"  Should die: {should} (reason: {reason})")
    fe = eve.free_energy()
    print(f"  Free energy: {fe['free_energy']:.2f} "
          f"(complexity={fe['complexity']:.2f})")

    # 操作 5: 繁殖
    print(f"\n--- 操作 4: 繁殖 (添加节点) ---")
    can_reproduce = eve.reproduce_decision()
    print(f"  Can reproduce: {can_reproduce}")
    if can_reproduce:
        child = eve.spawn("Eve.g1")
        if child:
            print(f"  Child: {child.genome.name}, "
                  f"ATP inherited: {child.atp.current:.1f}")

    # 导出经验
    print(f"\n--- 操作 5b: 导出经验 (Lamarckian 传递) ---")
    exp_path = os.path.join(workspace, "eve_experience.json")
    result = eve.export_experience(exp_path)
    print(f"  Exported: {result}")

    print(f"\n最终状态:")
    print(f"  {eve.summary()}")


def demo_colony():
    """演示群落的图论特性。"""
    print("\n" + "=" * 60)
    print("  4. 群落 (信息图 + 拉普拉斯扩散)")
    print("=" * 60)

    workspace = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace")
    colony = Colony(
        founder_names=["Eve", "Adam", "Lilith"],
        work_dir=workspace,
        capacity=8,
    )

    print(f"\n初始状态:")
    print(colony.summary())

    # 运行几个 tick
    tasks = [
        "Design the architecture of a self-organizing system",
        "Implement morphogen diffusion on a graph",
        "Analyze emergent properties of multi-agent networks",
        "Debug the error in the Laplacian computation",
        "Create a visualization of the colony network",
    ]

    for i, task in enumerate(tasks):
        result = colony.metabolize(task)
        print(f"\nTick {result['tick']}: "
              f"pop={result['population']}, "
              f"λ₂={result['connectivity']:.4f}, "
              f"births={len(result['births'])}, "
              f"deaths={len(result['deaths'])}")

        # 显示角色分布
        roles = {}
        for name, info in result['agents'].items():
            role = info['role']
            roles[role] = roles.get(role, 0) + 1
        print(f"  Roles: {roles}")

    # 图分析
    print(f"\n=== 图分析 ===")
    L = colony.laplacian()
    if L.size > 0:
        eigenvalues = np.sort(np.real(np.linalg.eigvals(L)))
        print(f"  拉普拉斯特征值: {[f'{e:.4f}' for e in eigenvalues]}")
        print(f"  λ₂ (代数连通度): {eigenvalues[1] if len(eigenvalues) > 1 else 0:.4f}")
        if len(eigenvalues) > 1 and eigenvalues[1] > 0:
            print(f"  群落连通: ✓ (信息可以扩散到所有节点)")
        else:
            print(f"  群落断裂: ✗ (存在隔离的子群)")

    # 涌现检测
    emergence = colony.detect_emergence()
    print(f"\n因果涌现检测:")
    print(f"  微观熵: {emergence.get('micro_entropy', 0):.2f} bit")
    print(f"  宏观熵: {emergence.get('macro_entropy', 0):.2f} bit")
    print(f"  压缩:   {emergence.get('compression', 0):.2f}")
    print(f"  涌现:   {'✓ YES' if emergence.get('emergence') else '· NOT YET'}")

    print(f"\n最终状态:")
    print(colony.summary())


def run_evolution(generations: int = 10, verbose: bool = True):
    """运行进化实验。"""
    print("\n" + "=" * 60)
    print(f"  5. 进化实验 ({generations} 代)")
    print("=" * 60)

    workspace = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace")
    colony = Colony(
        founder_names=["Eve", "Adam"],
        work_dir=workspace,
        capacity=8,
    )

    engine = EvolutionEngine(colony)
    print(f"\n初始群落: {colony.population} agents")
    print(f"运行 {generations} 代...\n")

    history = engine.run(generations, verbose=verbose)

    # 报告
    print(f"\n{engine.report()}")

    # 保存
    history_path = os.path.join(workspace, "evolution_history.json")
    engine.save_history(history_path)
    print(f"\n进化历史已保存: {history_path}")

    # 保存群落状态
    colony_path = os.path.join(workspace, "colony_state.json")
    colony.save(colony_path)
    print(f"群落状态已保存: {colony_path}")

    return engine


# ══════════════════════════════════════════════════════════════
#  内部工具: 根据顶部配置构建 executor
# ══════════════════════════════════════════════════════════════

def _get_executor():
    """读取顶部配置, 构建并返回 executor。如果 MODE=simulated 返回 None。"""
    mode = MODE.lower().strip()

    if mode == "openai":
        if not OPENAI_API_KEY:
            print("❌ 错误: MODE='openai' 但 OPENAI_API_KEY 为空。")
            print("   请在文件顶部填写: OPENAI_API_KEY = \"sk-...\"")
            sys.exit(1)
        return build_executor(
            mode="openai",
            openai_key=OPENAI_API_KEY,
            openai_model=OPENAI_MODEL,
            openai_base_url=OPENAI_BASE_URL,
        )

    elif mode == "anthropic":
        if not ANTHROPIC_API_KEY:
            print("❌ 错误: MODE='anthropic' 但 ANTHROPIC_API_KEY 为空。")
            print("   请在文件顶部填写: ANTHROPIC_API_KEY = \"sk-ant-...\"")
            sys.exit(1)
        return build_executor(
            mode="anthropic",
            anthropic_key=ANTHROPIC_API_KEY,
            anthropic_model=ANTHROPIC_MODEL,
        )

    elif mode == "ollama":
        return build_executor(
            mode="ollama",
            ollama_model=OLLAMA_MODEL,
        )

    else:
        return None  # simulated: agent 自己处理


def main():
    parser = argparse.ArgumentParser(
        description="Eden-Info: 信息论与人工生命",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py              # 运行 10 代进化
  python main.py --gen 50     # 运行 50 代进化
  python main.py --demo       # 演示所有功能
  python main.py --analyze    # 只显示信息论分析

信息论基础:
  Shannon (1948):  H(X) = -Σ p_i log₂ p_i
  Landauer (1961): E ≥ kT·ln2 per bit erased
  Eigen (1971):    μ·L < ln(s)
  Price (1970):    Δz̄ = Cov(w,z)/w̄
  Friston (2006):  F = complexity - accuracy
        """,
    )
    parser.add_argument("--gen", type=int, default=10,
                        help="进化代数 (默认 10)")
    parser.add_argument("--demo", action="store_true",
                        help="运行完整演示")
    parser.add_argument("--analyze", action="store_true",
                        help="只运行信息论分析")
    parser.add_argument("--quiet", action="store_true",
                        help="减少输出")

    args = parser.parse_args()

    print("╔══════════════════════════════════════════╗")
    print("║    Eden-Info: 信息论与人工生命           ║")
    print("║    Information Theory & Artificial Life   ║")
    print("╚══════════════════════════════════════════╝")

    if args.analyze:
        demo_info_theory()
        demo_genome()
    elif args.demo:
        demo_info_theory()
        demo_genome()
        demo_agent()
        demo_colony()
        run_evolution(generations=args.gen, verbose=not args.quiet)
    else:
        run_evolution(generations=args.gen, verbose=not args.quiet)

    print("\n✓ Done.")


if __name__ == "__main__":
    main()
