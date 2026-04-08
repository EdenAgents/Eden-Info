"""
Information-Theoretic Colony — Self-Organizing System on Graph / 信息论群落 — 图上的自组织系统 
================================
Colony = Directed Information Graph G = (V, E)
群落 = 有向信息图 G = (V, E)
Nodes V = agents / 节点 V = agents
Edges E = information flow (morphogen diffusion, ECM signals) / 边 E = 信息流 (形态素扩散, ECM 信号)

Core Mathematics / 核心数学:
- Graph Laplacian L = D - A / 图拉普拉斯 L = D - A
- Diffusion equation: du/dt = -L·u + f(u) / 扩散方程: du/dt = -L·u + f(u)
- λ₂(L) = Algebraic connectivity (Fiedler value) / 代数连通度 (Fiedler 值)
  λ₂ = 0 → Colony fragmented / λ₂ = 0 → 群落断裂
  Large → Strong collective intelligence / λ₂ 大 → 集体智能强

- Notch lateral inhibition: neighbor role exclusion / Notch lateral inhibition: 邻居间角色互斥
  Local rules → Global role distribution emergence / 局部规则 → 全局角色分布涌现

Sources / 出处:
- Turing (1952): The Chemical Basis of Morphogenesis (reaction-diffusion) / 形态发生的化学基础 (反应-扩散)
- Chung (1997): Spectral Graph Theory / 谱图理论
- Artavanis-Tsakonas (1999): Notch Signaling Pathway / Notch 信号通路
- Hoel (2013): Causal Emergence / 因果涌现
"""

import numpy as np
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum

from info_theory import (
    shannon_entropy, effective_information, hill,
    variational_free_energy, mutual_information
)
from genome import Genome, random_genome, N_BEHAVIOR
from agent import Agent


# ═══════════════════════════════════════════════════════════
#  ECM — Extracellular Matrix (Information Graph Edge Set) / ECM — 细胞外基质 (信息图的边集)
# ═══════════════════════════════════════════════════════════

@dataclass
class Signal:
    """A signal in ECM = a directed edge on graph / ECM 中的一条信号 = 图上的一条有向边"""
    source: str       # Sender name / 发送者名称
    signal_type: str  # Signal type (morphogen, Notch, alarm, ...) / 信号类型 (morphogen, Notch, alarm, ...)
    strength: float   # Signal strength [0, 1] / 信号强度 [0, 1]
    payload: dict     # Information carried by signal / 信号携带的信息
    timestamp: float  # Send time / 发送时间
    decay_rate: float = 0.15  # Decay rate per tick / 每 tick 衰减率


class ECM:
    """
    Extracellular Matrix = "Medium" of Information Graph / 细胞外基质 = 信息图的"介质"

    All agent communications go through ECM.
    所有 agent 间的通信都通过 ECM。
    Signals diffuse in ECM via graph Laplacian, decay over time.
    信号在 ECM 中按图拉普拉斯扩散，随时间衰减。
    Biology: ECM is protein fiber network + morphogen solution between cells.
    生物学: ECM 是细胞之间的蛋白质纤维网络 + 形态素溶液。
    Information theory: ECM is shared information bus, bandwidth determined by graph topology.
    信息论: ECM 是共享的信息总线，带宽由图拓扑决定。
    """

    def __init__(self, decay_rate: float = 0.15):
        self.signals: List[Signal] = []
        self.decay_rate = decay_rate
        self.history: List[dict] = []

    def emit(self, source: str, signal_type: str, strength: float,
             payload: dict = None):
        """Agent emits signal to ECM / agent 向 ECM 发射信号"""
        self.signals.append(Signal(
            source=source,
            signal_type=signal_type,
            strength=strength,
            payload=payload or {},
            timestamp=time.time(),
            decay_rate=self.decay_rate,
        ))

    def receive(self, receiver: str, signal_type: str = None) -> List[Signal]:
        """Agent receives signal from ECM (excluding self-emitted) / agent 从 ECM 接收信号 (排除自己发的)"""
        return [
            s for s in self.signals
            if s.source != receiver
            and (signal_type is None or s.signal_type == signal_type)
            and s.strength > 0.01
        ]

    def tick(self):
        """Time step: all signals decay / 时间步: 所有信号衰减"""
        surviving = []
        for s in self.signals:
            s.strength *= (1 - s.decay_rate)
            if s.strength > 0.01:
                surviving.append(s)
        self.signals = surviving

    def signal_entropy(self) -> float:
        """Shannon entropy of signals in ECM (communication diversity) / ECM 中信号的 Shannon 熵 (通信多样性)"""
        if not self.signals:
            return 0.0
        types = [s.signal_type for s in self.signals]
        type_counts = {}
        for t in types:
            type_counts[t] = type_counts.get(t, 0) + 1
        probs = np.array(list(type_counts.values()), dtype=float)
        return shannon_entropy(probs)


# ═══════════════════════════════════════════════════════════
#  Role System — Notch Lateral Inhibition / 角色系统 — Notch lateral inhibition
# ═══════════════════════════════════════════════════════════

class Role(Enum):
    """
    Roles Agent Can Differentiate Into / Agent 可以分化成的角色

    Roles are not assigned, emerge through Notch lateral inhibition:
    角色不是分配的，是通过 Notch 侧向抑制涌现的:
    - If neighbor is RESEARCHER → I'm inhibited → differentiate into BUILDER
    - 如果邻居已经是 RESEARCHER → 我被抑制 → 分化为 BUILDER
    - Local exclusion → global diversity / 局部互斥 → 全局多样性
    """
    RESEARCHER = "researcher"       # 深度分析
    BUILDER = "builder"            # 代码/结构
    COMMUNICATOR = "communicator"  # 总结/翻译
    GUARDIAN = "guardian"          # 质量/安全
    EXPLORER = "explorer"         # 创新/试错


def notch_differentiation(agent: Agent, neighbor_roles: List[str]) -> str:
    """
    Notch lateral inhibition: 根据邻居的角色决定自己的角色 / Determine Role Based on Neighbors' Roles

    Algorithm / 算法:
    1. Count neighbor role distribution / 统计邻居的角色分布
    2. Select least common role (complementary) / 选择最少出现的角色 (互补)
    3. Modulated by Su_H gene: high Su_H → more specialized / 受 Su_H 基因调控: Su_H 高 → 更倾向于专业化

    Biology: Delta-Notch signaling → like-cell exclusion → checkerboard pattern emergence
    生物学: Delta-Notch 信号 → 同类细胞互斥 → 棋盘格模式涌现
    """
    pheno = agent.genome.phenotype_dict()

    # 统计邻居角色
    role_counts = {r.value: 0 for r in Role}
    for r in neighbor_roles:
        if r in role_counts:
            role_counts[r] += 1

    # 基因偏好: 不同基因让 agent 倾向于不同角色
    gene_affinity = {
        Role.RESEARCHER.value: pheno["hh"] * pheno["dpp"],
        Role.BUILDER.value: pheno["arm"] * pheno["MAPK"],
        Role.COMMUNICATOR.value: pheno["Dl"] * pheno["N"],
        Role.GUARDIAN.value: pheno["Toll"] * pheno["Rel"],
        Role.EXPLORER.value: pheno["wg"] * pheno["Egfr"],
    }

    # 综合得分 = 基因亲和力 - 邻居密度 (Notch 抑制)
    su_h = pheno["Su_H"]  # 专业化程度
    scores = {}
    for role in Role:
        # 邻居越多 → 越被抑制 (lateral inhibition)
        inhibition = role_counts[role.value] * 0.3
        # 基因亲和力 × 专业化程度
        affinity = gene_affinity[role.value] * (0.5 + 0.5 * su_h)
        scores[role.value] = affinity - inhibition

    # 选择得分最高的角色
    best_role = max(scores, key=scores.get)
    return best_role


# ═══════════════════════════════════════════════════════════
#  Colony Class — Information Graph / Colony 类 — 信息图
# ═══════════════════════════════════════════════════════════

class Colony:
    """
    Colony = Directed Information Graph G = (V, E) / 群落 = 信息有向图 G = (V, E)

    V = agents (nodes) / V = agents (节点)
    E = ECM signals (edges) / E = ECM 信号 (边)

    Graph Laplacian L = D - A determines / 图拉普拉斯 L = D - A 决定:
    - Morphogen diffusion speed / 形态素扩散速度
    - Colony connectivity (λ₂) / 群落连通性 (λ₂)
    - Role differentiation pattern / 角色分化模式
    - Causal emergence detection / 因果涌现检测
    """

    def __init__(self, founder_names: List[str],
                 work_dir: str = "./workspace",
                 capacity: int = 10):
        self.agents: List[Agent] = []
        self.ecm = ECM()
        self.tick_count = 0
        self.capacity = capacity
        self.work_dir = work_dir
        self.chronicle: List[dict] = []
        self.roles: Dict[str, str] = {}

        # 创建创始人
        for name in founder_names:
            genome = random_genome(name)
            agent = Agent(genome, work_dir)
            self.agents.append(agent)
            self.roles[name] = Role.RESEARCHER.value
            self._log(f"Founded: {name} (gen 0)")

    @property
    def alive_agents(self) -> List[Agent]:
        return [a for a in self.agents if a.alive]

    @property
    def population(self) -> int:
        return len(self.alive_agents)

    # ─── Graph Laplacian / 图拉普拉斯 ─────────────────────────────────

    def adjacency_matrix(self) -> np.ndarray:
        """
        Build Adjacency Matrix A / 构建邻接矩阵 A

        A[i,j] = sum of signal strengths between agent_i and agent_j.
        A[i,j] = agent_i 和 agent_j 之间的信号强度之和。
        If no signal between them → A[i,j] = 0 (not adjacent).
        如果它们之间没有信号 → A[i,j] = 0 (不相邻)。
        """
        alive = self.alive_agents
        n = len(alive)
        if n == 0:
            return np.array([[]])

        A = np.zeros((n, n))
        names = [a.genome.name for a in alive]

        for signal in self.ecm.signals:
            if signal.source in names:
                i = names.index(signal.source)
                for j, name in enumerate(names):
                    if name != signal.source:
                        A[i, j] += signal.strength

        # 对称化 (无向图近似)
        A = (A + A.T) / 2
        return A

    def laplacian(self) -> np.ndarray:
        """
        图拉普拉斯 L = D - A / Graph Laplacian L = D - A

        性质 / Properties:
        - L 是半正定的 (所有特征值 ≥ 0) / L is positive semi-definite (all eigenvalues ≥ 0)
        - λ₁ = 0 (总是) / λ₁ = 0 (always)
        - λ₂ = 代数连通度 (Fiedler 值) / λ₂ = algebraic connectivity (Fiedler value)
        - λ₂ = 0 → 图不连通 (群落分裂) / λ₂ = 0 → graph disconnected (colony split)
        """
        A = self.adjacency_matrix()
        if A.size == 0:
            return A
        D = np.diag(A.sum(axis=1))
        return D - A

    def algebraic_connectivity(self) -> float:
        """
        代数连通度 λ₂ (Fiedler 值) / Algebraic Connectivity λ₂ (Fiedler Value)

        λ₂ > 0 → 群落连通 / λ₂ > 0 → colony connected
        λ₂ 越大 → 信息传播越快 → 集体智能越强
        Larger λ₂ → faster information propagation → stronger collective intelligence
        """
        L = self.laplacian()
        if L.size <= 1:
            return 0.0
        eigenvalues = np.sort(np.real(np.linalg.eigvals(L)))
        if len(eigenvalues) < 2:
            return 0.0
        return float(eigenvalues[1])

    # ─── Morphogen Diffusion / 形态素扩散 ─────────────────────────────────

    def diffuse_morphogens(self, diffusion_rate: float = 0.1):
        """
        形态素在图上扩散 / Morphogen Diffusion on Graph

        du/dt = -D·L·u + f(u)

        D = 扩散系数 / D = diffusion coefficient
        L = 图拉普拉斯 / L = graph Laplacian
        u = 各节点的形态素浓度 / u = morphogen concentration at each node
        f(u) = 反应项 (每个 agent 自身的产生/消耗) / f(u) = reaction term (each agent's production/consumption)

        出处: Turing (1952), 但在离散图上。
        Source: Turing (1952), but on discrete graph.
        """
        alive = self.alive_agents
        n = len(alive)
        if n < 2:
            return

        L = self.laplacian()
        if L.size == 0:
            return

        # 每个 agent 的信念向量作为"形态素浓度"
        U = np.array([a.belief for a in alive])  # n × N_BEHAVIOR

        # 扩散步
        for dim in range(min(N_BEHAVIOR, U.shape[1])):
            u = U[:, dim]
            # du = -D * L @ u (离散化)
            du = -diffusion_rate * L @ u
            U[:, dim] = np.clip(u + du, 0, 1)

        # 写回
        for i, agent in enumerate(alive):
            agent.belief = U[i]

    # ─── Metabolic Cycle (Whole Colony) / 代谢循环 (整个群落) ─────────────────────────

    def metabolize(self, task: str, executor=None) -> dict:
        """
        群落的一次代谢循环 / One Metabolic Cycle of Colony

        1. ECM 衰减 (旧信号消失) / ECM decay (old signals disappear)
        2. 形态素扩散 (信念同步) / Morphogen diffusion (belief sync)
        3. Notch 角色分化 / Notch role differentiation
        4. 每个 agent 执行任务 / Each agent executes task
        5. 每个 agent 向 ECM 发射信号 / Each agent emits signal to ECM
        6. 检查繁殖/死亡 / Check reproduction/death
        7. 记录状态 / Record state
        """
        self.tick_count += 1
        result = {
            "tick": self.tick_count,
            "task": task,
            "agents": {},
            "births": [],
            "deaths": [],
        }

        alive = self.alive_agents
        if not alive:
            result["extinction"] = True
            self._log("EXTINCTION: All agents dead")
            return result

        # 1. ECM 衰减
        self.ecm.tick()

        # 2. 形态素扩散
        self.diffuse_morphogens()

        # 3. Notch 角色分化
        for agent in alive:
            neighbor_roles = [
                self.roles.get(a.genome.name, "researcher")
                for a in alive if a.genome.name != agent.genome.name
            ]
            new_role = notch_differentiation(agent, neighbor_roles)
            old_role = self.roles.get(agent.genome.name)
            if old_role != new_role:
                self._log(f"{agent.genome.name}: {old_role} → {new_role} (Notch)")
            self.roles[agent.genome.name] = new_role

        # 4. 每个 agent 执行任务
        for agent in alive:
            role = self.roles.get(agent.genome.name, "researcher")
            role_prefix = {
                "researcher": "Analyze deeply: ",
                "builder": "Build/implement: ",
                "communicator": "Summarize and explain: ",
                "guardian": "Check for errors in: ",
                "explorer": "Find novel approaches to: ",
            }
            modified_task = role_prefix.get(role, "") + task

            agent_result = agent.execute_task(modified_task, executor)
            result["agents"][agent.genome.name] = {
                "role": role,
                "fitness": agent_result.get("fitness", 0),
                "atp": agent.atp.current,
                "alive": agent.alive,
                "output": agent_result.get("output", "")[:200],
            }

        # 5. 向 ECM 发射信号
        for agent in alive:
            if agent.alive:
                # Delta 信号 (Notch 系统)
                pheno = agent.genome.phenotype_dict()
                self.ecm.emit(
                    source=agent.genome.name,
                    signal_type="Delta",
                    strength=pheno["Dl"],
                    payload={"role": self.roles.get(agent.genome.name)},
                )
                # 形态素信号
                self.ecm.emit(
                    source=agent.genome.name,
                    signal_type="morphogen",
                    strength=0.3,
                    payload={"belief_mean": float(np.mean(agent.belief))},
                )

        # 6. 繁殖与死亡
        new_agents = []
        for agent in list(self.alive_agents):
            # 死亡检查
            if not agent.alive:
                result["deaths"].append(agent.genome.name)
                self._log(f"DEATH: {agent.genome.name} "
                          f"(reason: {getattr(agent, 'death_reason', '?')})")
                continue

            # 繁殖检查
            if (agent.reproduce_decision() and
                    self.population + len(new_agents) < self.capacity):
                child_name = f"{agent.genome.name}.g{agent.genome.generation + 1}_{self.tick_count}"
                child = agent.spawn(child_name)
                if child:
                    new_agents.append(child)
                    result["births"].append(child_name)
                    self._log(f"BIRTH: {agent.genome.name} → {child_name} "
                              f"(mutations: {len(child.genome.mutations_log)})")

        # 添加新生 agent
        for child in new_agents:
            self.agents.append(child)
            self.roles[child.genome.name] = Role.EXPLORER.value

        # 7. 更新结果
        result["population"] = self.population
        result["ecm_signals"] = len(self.ecm.signals)
        result["connectivity"] = self.algebraic_connectivity()
        result["signal_entropy"] = self.ecm.signal_entropy()

        return result

    # ─── Causal Emergence Detection / 因果涌现检测 ────────────────────────────────

    def detect_emergence(self) -> dict:
        """
        检测群落是否展现因果涌现 / Detect if Colony Shows Causal Emergence

        微观 = 每个 agent 的基因组向量 / Micro = each agent's genome vector
        宏观 = 角色分布 + 平均信念 / Macro = role distribution + average belief

        如果宏观描述的有效信息 > 微观 → 涌现
        If macro description's effective information > micro → emergence

        出处: Hoel (2013) / Source:
        """
        alive = self.alive_agents
        if len(alive) < 2:
            return {"emergence": False, "reason": "too few agents"}

        # 微观状态: 所有 agent 的基因向量拼接
        micro = np.array([a.genome.gene_vector() for a in alive])

        # 宏观状态: 角色分布 + 平均信念
        role_counts = np.zeros(len(Role))
        for i, role in enumerate(Role):
            role_counts[i] = sum(
                1 for a in alive
                if self.roles.get(a.genome.name) == role.value
            )
        mean_belief = np.mean([a.belief for a in alive], axis=0)
        macro = np.concatenate([role_counts / max(1, len(alive)), mean_belief])

        return effective_information(micro, macro.reshape(1, -1))

    # ─── Statistics / 统计 ────────────────────────────────────────

    def role_entropy(self) -> float:
        """Shannon entropy of role distribution. High = diverse, low = monoculture. / 角色分布的 Shannon 熵。高 = 多样, 低 = 单一文化。"""
        alive = self.alive_agents
        if not alive:
            return 0.0
        roles = [self.roles.get(a.genome.name, "?") for a in alive]
        counts = {}
        for r in roles:
            counts[r] = counts.get(r, 0) + 1
        probs = np.array(list(counts.values()), dtype=float)
        return shannon_entropy(probs)

    def fitness_variance(self) -> float:
        """Fitness variance. High variance = strong selection pressure. / 适应度方差。高方差 = 选择压力大。"""
        alive = self.alive_agents
        if not alive:
            return 0.0
        fitnesses = [
            a.fitness_history[-1] if a.fitness_history else 0
            for a in alive
        ]
        return float(np.var(fitnesses))

    def snapshot(self) -> dict:
        """Colony state snapshot. / 群落状态快照。"""
        return {
            "tick": self.tick_count,
            "population": self.population,
            "roles": dict(self.roles),
            "role_entropy": self.role_entropy(),
            "connectivity": self.algebraic_connectivity(),
            "fitness_variance": self.fitness_variance(),
            "ecm_signals": len(self.ecm.signals),
            "signal_entropy": self.ecm.signal_entropy(),
            "agents": {
                a.genome.name: {
                    "generation": a.genome.generation,
                    "age": a.age,
                    "atp": a.atp.current,
                    "fitness": a.fitness_history[-1] if a.fitness_history else 0,
                    "role": self.roles.get(a.genome.name, "?"),
                }
                for a in self.alive_agents
            },
        }

    # ─── Persistence / 持久化 ──────────────────────────────────────

    def save(self, filepath: str):
        """Save colony state. / 保存群落状态。"""
        state = {
            "tick": self.tick_count,
            "capacity": self.capacity,
            "agents": [a.to_dict() for a in self.agents],
            "roles": self.roles,
            "chronicle": self.chronicle[-100:],
        }
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str, work_dir: str = "./workspace") -> 'Colony':
        """Load colony state. / 加载群落状态。"""
        with open(filepath) as f:
            state = json.load(f)

        colony = cls.__new__(cls)
        colony.tick_count = state["tick"]
        colony.capacity = state.get("capacity", 10)
        colony.work_dir = work_dir
        colony.ecm = ECM()
        colony.chronicle = state.get("chronicle", [])
        colony.roles = state.get("roles", {})
        colony.agents = [
            Agent.from_dict(d, work_dir) for d in state["agents"]
        ]
        return colony

    # ─── Internal / 内部 ────────────────────────────────────────

    def _log(self, message: str):
        self.chronicle.append({
            "tick": self.tick_count,
            "message": message,
            "timestamp": time.time(),
        })

    def summary(self) -> str:
        snap = self.snapshot()
        lines = [
            f"═══ Colony (tick {snap['tick']}) ═══",
            f"Population: {snap['population']}/{self.capacity}",
            f"Role entropy: {snap['role_entropy']:.2f} bit",
            f"Connectivity λ₂: {snap['connectivity']:.4f}",
            f"ECM signals: {snap['ecm_signals']}",
            f"",
            "Agents:",
        ]
        for name, info in snap["agents"].items():
            lines.append(
                f"  {name} [{info['role']}] gen={info['generation']} "
                f"age={info['age']} atp={info['atp']:.1f} "
                f"fitness={info['fitness']:.3f}"
            )
        return "\n".join(lines)
