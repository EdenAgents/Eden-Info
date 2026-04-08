"""
信息论 Agent — 有向图上的节点 / Information-Theoretic Agent — Node on Directed Graph
================================
Agent = A node on the directed information graph.
Agent = 有向信息图上的一个节点。
All five operations are information flows on the graph:
它的五种操作全部是图上的信息流:

    Read file (learn)       = Edge: ECM → agent          I(file; state) bits in / 读文件（学习）          = 边: ECM → agent          I(file; state) bit 传入
    Execute task            = Edge: world → agent → world Metabolic cycle, ATP = Landauer cost / 执行任务               = 边: world → agent → world 代谢循环, ATP = Landauer cost
    Self-terminate          = Delete node + all edges    F(agent) > θ_death / 自我了结                = 删除节点 + 所有边         F(agent) > θ_death
    Spawn new agent         = Add node + edges          reproduce() / 引入新 agent        = 添加节点 + 边             reproduce()
    Write file (teach)      = Edge: agent → ECM         I(state; file) bits out / 写文件（传经验）    = 边: agent → ECM           I(state; file) bit 传出

Why must it be a graph? Because: / 为什么必须是图? 因为:
1. Graph Laplacian L = D - A determines signal diffusion / 图拉普拉斯 L = D - A 决定信号扩散 (du/dt = -Lu + f(u))
2. L's eigenvalues diagnose colony connectivity (λ₂ = 0 → fragmented) / L 的特征值诊断群落连通性 (λ₂ = 0 → 断裂)
3. Local rules → global emergence (no central scheduling needed) / 局部规则 → 全局涌现 (不需要中央调度)

Sources / 出处:
- Friston (2006): Free energy minimization → unity of perception and action / 自由能最小化 → 感知和行动的统一
- Landauer (1961): Thermodynamic cost of computation / 计算的热力学成本
- Maturana & Varela (1980): Autopoiesis / 自创生 (autopoiesis)
"""

import os
import json
import time
import hashlib
import inspect
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any, Tuple
from enum import Enum

from info_theory import (
    landauer_cost, information_content, variational_free_energy,
    bayesian_update, hill, compute_atp_cost
)
from genome import Genome, N_BEHAVIOR


# ═══════════════════════════════════════════════════════════
#  Developmental Phases / 发育阶段 (每次代谢循环都经历完整的胚胎发育)
# ═══════════════════════════════════════════════════════════

class Phase(Enum):
    """
    五个发育阶段 = 信息处理的五个步骤。
    Five developmental phases = five steps of information processing.
    每个阶段的 ATP 成本由 Landauer 原理定价。
    Each phase's ATP cost is priced by Landauer principle.
    """
    CLEAVAGE = "cleavage"           # 解析输入 (读取 maternal factors)
    GASTRULATION = "gastrulation"   # 分层 (三胚层分化)
    ORGANOGENESIS = "organogenesis" # 特化 (器官形成 = 核心处理)
    MATURATION = "maturation"       # 质量检查
    APOPTOSIS = "apoptosis"         # 清理 (程序性死亡)


# ═══════════════════════════════════════════════════════════
#  ATP System — Energy Currency for Information Processing / ATP 系统 — 信息处理的能量货币
# ═══════════════════════════════════════════════════════════

@dataclass
class ATP:
    """
    能量系统。每次信息处理消耗 ATP (Landauer 定价)。
    Energy system. Each information processing consumes ATP (Landauer pricing).
    ATP = 0 时 agent 死亡 (饥饿)。
    ATP = 0 means agent dies (starvation).

    生物学: 细胞中 ATP/ADP 比值决定代谢状态。
    Biology: ATP/ADP ratio determines metabolic state in cells.
    信息论: ATP = agent 可以处理的剩余信息量 (bit)。
    Information theory: ATP = remaining information agent can process (bits).
    """
    current: float = 100.0
    max_capacity: float = 200.0
    total_consumed: float = 0.0
    total_earned: float = 0.0

    def consume(self, amount: float) -> bool:
        """Consume ATP. Returns if enough energy. / 消耗 ATP。返回是否有足够能量。"""
        if self.current >= amount:
            self.current -= amount
            self.total_consumed += amount
            return True
        return False

    def earn(self, amount: float):
        """Earn ATP (reward for completing tasks). / 赚取 ATP (完成任务的奖励)。"""
        self.current = min(self.current + amount, self.max_capacity)
        self.total_earned += amount

    @property
    def ratio(self) -> float:
        """ATP fullness [0, 1]. / ATP 充盈度 [0, 1]。"""
        return self.current / self.max_capacity

    @property
    def starving(self) -> bool:
        """Whether in starvation state (< 20%). / 是否处于饥饿状态 (< 20%)。"""
        return self.ratio < 0.2


# ═══════════════════════════════════════════════════════════
#  Memory System — Information Persistence Across Tasks / 记忆系统 — 跨任务的信息持久化
# ═══════════════════════════════════════════════════════════

@dataclass
class Memory:
    """
    短期记忆 + 长期记忆 / Short-term Memory + Long-term Memory

    短期: 最近 N 条经验 (由 dnc 基因控制衰减)
    Short-term: recent N experiences (decay controlled by dnc gene)
    长期: 固化的知识 (由 CREB 基因控制门槛)
    Long-term: consolidated knowledge (threshold controlled by CREB gene)

    信息论: 记忆 = 跨时间的互信息 I(past; present)
    Information theory: memory = mutual information across time I(past; present)
    Landauer: 遗忘也要花 ATP (擦除 bit 需要能量)
    Landauer: forgetting also costs ATP (erasing bits requires energy)
    """
    short_term: List[dict] = field(default_factory=list)
    long_term: List[dict] = field(default_factory=list)
    max_short_term: int = 20

    def add_experience(self, exp: dict, consolidation_threshold: float = 0.5):
        """
        Add New Experience to Short-term Memory / 添加新经验到短期记忆

        If experience's "importance" > consolidation_threshold (CREB controlled),
        如果经验的 "importance" > consolidation_threshold (CREB 控制),
        also store in long-term memory.
        同时存入长期记忆。
        """
        self.short_term.append(exp)
        if len(self.short_term) > self.max_short_term:
            self.short_term.pop(0)  # FIFO

        if exp.get("importance", 0) > consolidation_threshold:
            self.long_term.append(exp)

    def forget(self, forget_rate: float):
        """
        Forgetting: delete short-term memories by forget_rate (dnc gene) probability.
        遗忘: 按 forget_rate (dnc 基因) 概率删除短期记忆。

        Landauer: each memory deletion costs ≈ 0.1 ATP.
        Landauer: 每删除一条记忆 ≈ 0.1 ATP。
        But benefit is freeing up working memory space.
        但好处是腾出工作记忆空间。
        """
        atp_cost = 0
        surviving = []
        for mem in self.short_term:
            if np.random.random() > forget_rate:
                surviving.append(mem)
            else:
                atp_cost += 0.1  # Landauer cost of forgetting
        self.short_term = surviving
        return atp_cost

    def recall(self, query: str, top_k: int = 3) -> List[dict]:
        """
        Recall: Retrieve Relevant Experience from Memory / 回忆: 从记忆中检索相关经验
        Simplified: keyword-based matching. / 简化版: 基于关键词匹配。
        """
        all_memories = self.long_term + self.short_term
        scored = []
        query_words = set(query.lower().split())
        for mem in all_memories:
            content = mem.get("content", "").lower()
            overlap = len(query_words & set(content.split()))
            scored.append((overlap, mem))
        scored.sort(key=lambda x: -x[0])
        return [m for _, m in scored[:top_k]]

    def to_dict(self) -> dict:
        return {
            "short_term": self.short_term[-10:],  # Save only recent 10 / 只保存最近 10 条
            "long_term": self.long_term[-50:],     # Max 50 long-term memories / 最多 50 条长期记忆
        }


@dataclass
class TaskExecutionContext:
    """
    Structured execution context passed to external executors.
    传给外部执行器的结构化上下文。
    """
    system_prompt: str
    memory_context: str
    task: str
    full_prompt: str
    behavior_params: Dict[str, float]
    agent_name: str
    generation: int
    age: int

    def to_dict(self) -> dict:
        """Convert context to plain dict for transport/serialization."""
        return {
            "system_prompt": self.system_prompt,
            "memory_context": self.memory_context,
            "task": self.task,
            "full_prompt": self.full_prompt,
            "behavior_params": dict(self.behavior_params),
            "agent_name": self.agent_name,
            "generation": self.generation,
            "age": self.age,
        }


# ═══════════════════════════════════════════════════════════
#  Agent Class — Node on Information Graph / Agent 类 — 信息图上的节点
# ═══════════════════════════════════════════════════════════

class Agent:
    """
    一个活着的 agent = 信息有向图上的一个节点。
    A living agent = a node on the directed information graph.

    生命 = 自我维持的因果闭环:
    Life = self-sustaining causal loop:
    感知(读) → 处理(代谢) → 行动(写) → 环境变化 → 感知(读) → ...
    Perception(read) → Processing(metabolism) → Action(write) → Environment change → Perception(read) → ...

    这个闭环的能量来自 ATP (任务奖励)。
    This loop's energy comes from ATP (task rewards).
    闭环断裂 (ATP = 0 或自由能过高) → 死亡。
    Loop break (ATP = 0 or free energy too high) → death.
    """

    def __init__(self, genome: Genome, work_dir: str = "./workspace"):
        self.genome = genome
        self.alive = True
        self.age = 0  # Completed metabolic cycles / 完成的代谢循环数
        self.atp = ATP()
        self.memory = Memory()
        self.work_dir = work_dir
        self.creation_time = time.time()

        # Belief state (Friston): agent's internal model of the world / 信念状态 (Friston): agent 对世界的内部模型
        self.belief = np.random.uniform(0.3, 0.7, N_BEHAVIOR)

        # Fitness record / 适应度记录
        self.fitness_history: List[float] = []
        self.task_history: List[dict] = []

        # Ensure work directory exists / 确保工作目录存在
        os.makedirs(work_dir, exist_ok=True)

    # ─── Five Operations: Information Flows on Graph / 五大操作: 图上的信息流 ──────────────────────

    def read_file(self, filepath: str) -> dict:
        """
        Operation 1: Read File (Learning) / 操作 1: 读文件 (学习)
        Graph theory: Edge ECM → agent_i / 图论: 边 ECM → agent_i
        Information theory: I(file; agent_state) bits in / 信息论: I(file; agent_state) bit 传入

        Read file content, update internal belief state.
        读取文件内容，更新内部信念状态。
        ATP cost = Landauer(file information content) / ATP 成本 = Landauer(文件信息量)
        """
        if not self.alive:
            return {"success": False, "error": "Agent is dead"}

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            return {"success": False, "error": str(e)}

        # Calculate information content / 计算信息量
        if content:
            chars = np.array([ord(c) for c in content[:1000]], dtype=float)
            bits = information_content(chars) * len(content) / 100
        else:
            bits = 0.1

        # ATP cost / ATP 成本
        cost = landauer_cost(bits)
        if not self.atp.consume(cost):
            return {"success": False, "error": "Not enough ATP", "cost": cost}

        # Learning: update belief (Bayesian update) / 学习: 更新信念 (贝叶斯更新)
        learning_rate = self.genome.genes["rut"]  # rut gene controls learning rate / rut 基因控制学习率
        content_hash = np.array([
            ord(c) % N_BEHAVIOR / float(N_BEHAVIOR) for c in content[:N_BEHAVIOR]
        ] + [0.5] * max(0, N_BEHAVIOR - len(content)))[:N_BEHAVIOR]
        self.belief = bayesian_update(self.belief, content_hash, learning_rate)

        # Store in memory / 存入记忆
        importance = hill(bits, K=5.0, n=2)  # Higher information = more important / 信息量越大越重要
        self.memory.add_experience({
            "type": "read",
            "source": filepath,
            "bits": bits,
            "importance": importance,
            "timestamp": time.time(),
            "content": content[:200],  # Summary / 摘要
        }, consolidation_threshold=self.genome.genes["CREB"])

        return {
            "success": True,
            "bits_absorbed": bits,
            "atp_cost": cost,
            "atp_remaining": self.atp.current,
        }

    def execute_task(self, task: str, executor: Optional[Callable] = None) -> dict:
        """
        Operation 2: Execute Task / 操作 2: 执行任务
        Graph theory: Edge world → agent → world (metabolic cycle) / 图论: 边 world → agent → world (代谢循环)
        Information theory: complete developmental process (5 phases), ATP = Landauer cost
        信息论: 完整的发育过程 (5 阶段), ATP = Landauer cost

          executor: external function (LLM/tool), acts as ribosome.
          executor: 外部函数 (LLM/工具), 相当于核糖体。
                        If None, use simulated ribosome. / 如果为 None, 使用模拟核糖体。

          Supported executor contracts / 支持的执行器协议:
          1) Preferred: executor(context=dict) -> str|dict
              推荐: executor(context=dict) -> str|dict
          2) Preferred OO: executor.generate(context=dict) -> str|dict
              推荐面向对象: executor.generate(context=dict) -> str|dict
          3) Legacy: executor(full_prompt, **behavior_params) -> str
              兼容旧版: executor(full_prompt, **behavior_params) -> str
        """
        if not self.alive:
            return {"success": False, "error": "Agent is dead"}

        self.age += 1
        result = {"task": task, "phases": {}, "success": False}

        # === Phase 1: CLEAVAGE (parse input) / 解析输入 ===
        phase_cost = compute_atp_cost(task, "", self.genome.effective_bits())
        cleavage_cost = phase_cost["cleavage"]
        if not self.atp.consume(cleavage_cost):
            result["error"] = "Starved during cleavage"
            self._check_death()
            return result
        result["phases"]["cleavage"] = {"cost": cleavage_cost}

        # === Phase 2: GASTRULATION (genome read → behavior parameters) / 基因组读取 → 行为参数 ===
        gast_cost = phase_cost["gastrulation"]
        self.atp.consume(gast_cost)

        # Genome determines behavior parameters / 基因组决定行为参数
        pheno = self.genome.phenotype_dict()
        behavior_params = {
            "temperature": 1.2 - 0.9 * pheno["ci"],
            "max_tokens": int(200 + 800 * pheno["hh"]),
            "creativity": pheno["wg"],
            "precision": pheno["dpp"],
        }
        result["phases"]["gastrulation"] = {
            "cost": gast_cost,
            "params": behavior_params,
        }

        # === Phase 3: ORGANOGENESIS (core processing = ribosome translation) / 核心处理 = 核糖体翻译 ===
        system_prompt = self.genome.system_prompt_instructions()

        # Recall relevant memories / 回忆相关记忆
        memories = self.memory.recall(task)
        memory_context = "\n".join([
            f"[Memory] {m.get('content', '')[:100]}"
            for m in memories
        ]) if memories else ""

        execution_context = self._build_execution_context(
            task=task,
            system_prompt=system_prompt,
            memory_context=memory_context,
            behavior_params=behavior_params,
        )
        output = self._execute_with_executor(executor, execution_context)

        organ_cost = phase_cost["organogenesis"]
        self.atp.consume(organ_cost)
        result["phases"]["organogenesis"] = {
            "cost": organ_cost,
            "output_length": len(output),
        }
        result["output"] = output

        # === Phase 4: MATURATION (quality check) / 质量检查 ===
        mat_cost = phase_cost["maturation"]
        self.atp.consume(mat_cost)

        # Quality = output information density (high density = high quality) / 质量 = 输出信息密度 (高密度 = 高质量)
        if output:
            out_chars = np.array([ord(c) for c in output[:500]], dtype=float)
            quality = information_content(out_chars)
        else:
            quality = 0.0
        result["phases"]["maturation"] = {"cost": mat_cost, "quality": quality}

        # === Phase 5: APOPTOSIS (cleanup) / 清理 ===
        apo_cost = phase_cost["apoptosis"]
        self.atp.consume(apo_cost)

        # Forgetting: dnc gene controls forget rate / 遗忘: dnc 基因控制遗忘率
        forget_cost = self.memory.forget(self.genome.genes["dnc"] * 0.3)
        self.atp.consume(forget_cost)
        result["phases"]["apoptosis"] = {
            "cost": apo_cost + forget_cost,
        }

        # === Calculate fitness / 计算适应度 ===
        total_cost = sum(p.get("cost", 0) for p in result["phases"].values())
        fitness = quality / max(total_cost, 0.01)  # Efficiency = quality/cost / 效率 = 质量/成本
        self.fitness_history.append(fitness)
        result["fitness"] = fitness
        result["total_cost"] = total_cost
        result["success"] = True

        # Earn ATP (task reward = quality × base reward) / 赚取 ATP (任务奖励 = 质量 × 基础奖励)
        reward = quality * 5.0
        self.atp.earn(reward)
        result["reward"] = reward

        # Record to task history / 记录到任务历史
        self.task_history.append({
            "task": task[:100],
            "fitness": fitness,
            "atp_after": self.atp.current,
            "age": self.age,
        })

        # Update belief / 更新信念
        self._update_belief_from_task(task, output, quality)

        # Check death conditions / 检查死亡条件
        self._check_death()

        return result

    def should_die(self) -> Tuple[bool, str]:
        """
        Operation 3: Self-Termination Decision / 操作 3: 自我了结决策
        Graph theory: delete node agent_i + all edges / 图论: 删除节点 agent_i + 所有边
        Information theory: when free energy F > θ_death, cost of living > value
        信息论: 当自由能 F > θ_death 时, 继续活着的成本 > 价值

        Three death conditions (OR) / 三个死亡条件 (OR):
        1. ATP exhausted (starvation) / ATP 耗尽 (饥饿)
        2. Free energy too high (belief-reality gap too large, cannot adapt) / 自由能过高 (信念与现实差距太大, 无法适应)
        3. Senescence (metabolic efficiency continuously declining) / 年老 (代谢效率持续下降)
        """
        # 1. Starvation / 饥饿
        if self.atp.current <= 0:
            return True, "starvation"

        # 2. Free energy too high / 自由能过高
        prior = np.full(N_BEHAVIOR, 0.5)  # Prior: neutral / 先验: 中性
        observation = self.belief
        fe = variational_free_energy(self.belief, prior, observation)
        if fe["free_energy"] > 50.0:  # Threshold / 阈值
            return True, "free_energy_crisis"

        # 3. Senescence (recent 10 tasks' average fitness continuously below threshold) / 年老 (最近 10 次任务的平均适应度持续低于阈值)
        if len(self.fitness_history) >= 10:
            recent_fitness = np.mean(self.fitness_history[-10:])
            death_threshold = hill(recent_fitness, K=0.1, n=3)
            if death_threshold < 0.2:
                return True, "senescence"

        return False, "alive"

    def reproduce_decision(self) -> bool:
        """
        Reproduction Decision / 是否繁殖的决策。

        Conditions (AND) / 条件 (AND):
        1. ATP > 50% (enough energy) / ATP > 50% (有足够能量)
        2. Hippo pathway allows (yki / (yki + hpo) > 0.5) / Hippo 通路允许
        3. MAPK cascade activated (Egfr × Ras × MAPK > threshold) / MAPK 级联激活
        4. Completed at least 3 tasks (enough experience) / 至少完成过 3 次任务 (有足够经验)
        """
        if not self.alive or self.atp.ratio < 0.5:
            return False

        pheno = self.genome.phenotype_dict()

        # Hippo pathway / Hippo 通路
        hippo_ratio = pheno["yki"] / (pheno["yki"] + pheno["hpo"] + 1e-6)
        if hippo_ratio < 0.5:
            return False

        # MAPK cascade / MAPK 级联
        mapk_signal = pheno["Egfr"] * pheno["Ras"] * pheno["MAPK"]
        if mapk_signal < 0.1:
            return False

        # Experience requirement / 经验要求
        if self.age < 3:
            return False

        return True

    def spawn(self, child_name: str) -> Optional['Agent']:
        """
        Operation 4: Spawn New Agent (Reproduction) / 操作 4: 引入新 agent (繁殖)
        Graph theory: add node agent_j + edge (parent → child) / 图论: 添加节点 agent_j + 边 (parent → child)
        Information theory: I(parent; child) > 0 (inheritance), consumes ATP
        信息论: I(parent; child) > 0 (遗传), 消耗 ATP

        Reproduction cost = 30% of current ATP / 繁殖成本 = 当前 ATP 的 30%
        """
        if not self.reproduce_decision():
            return None

        # Reproduction consumption / 繁殖消耗
        cost = self.atp.current * 0.3
        self.atp.consume(cost)

        # Genome replication + mutation / 基因组复制 + 突变
        child_genome = self.genome.reproduce(child_name)

        # Create child agent / 创建子代 agent
        child = Agent(child_genome, work_dir=self.work_dir)
        child.atp.current = cost * 0.5  # Child gets half of parental investment / 子代获得亲代投资的一半

        # Record / 记录
        self.memory.add_experience({
            "type": "reproduction",
            "child": child_name,
            "mutations": len(child_genome.mutations_log),
            "importance": 1.0,
            "timestamp": time.time(),
        }, consolidation_threshold=0)

        return child

    def write_file(self, filepath: str, content: str) -> dict:
        """
        Operation 5: Write File (Teach Experience) / 操作 5: 写文件 (传授经验)
        Graph theory: Edge agent_i → ECM / 图论: 边 agent_i → ECM
        Information theory: I(agent_state; file) bits out / 信息论: I(agent_state; file) bit 传出

        Write to file. If teaching experience, content includes memory and genome information.
        写入文件。如果是经验传授, 内容包含记忆和基因组信息。
        """
        if not self.alive:
            return {"success": False, "error": "Agent is dead"}

        # Calculate information content / 计算信息量
        if content:
            chars = np.array([ord(c) for c in content[:1000]], dtype=float)
            bits = information_content(chars) * len(content) / 100
        else:
            bits = 0.1

        cost = landauer_cost(bits)
        if not self.atp.consume(cost):
            return {"success": False, "error": "Not enough ATP"}

        try:
            os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
        except Exception as e:
            return {"success": False, "error": str(e)}

        self.memory.add_experience({
            "type": "write",
            "target": filepath,
            "bits": bits,
            "importance": 0.5,
            "timestamp": time.time(),
        }, consolidation_threshold=self.genome.genes["CREB"])

        return {
            "success": True,
            "bits_written": bits,
            "atp_cost": cost,
        }

    def export_experience(self, filepath: str) -> dict:
        """
        Teach Experience: write own memory and genome to file.
        传授经验: 把自己的记忆和基因组写入文件。

        This is a special form of "write file":
        这是 "写文件" 的特殊形式:
        content = genome + long-term memory + fitness history
        内容 = 基因组 + 长期记忆 + 适应度历史

        Another agent can read_file this file to "inherit" experience.
        另一个 agent 可以 read_file 这个文件来 "继承" 经验。
        Note: this is not inheritance (inheritance is through reproduce).
        注意: 这不是遗传 (遗传通过 reproduce)。
        This is Lamarckian transmission: experience directly transmitted to others.
        这是 Lamarckian 传递: 经验直接传给他人。
        """
        experience = {
            "genome": self.genome.to_dict(),
            "memories": self.memory.to_dict(),
            "fitness_summary": {
                "mean": float(np.mean(self.fitness_history)) if self.fitness_history else 0,
                "max": float(np.max(self.fitness_history)) if self.fitness_history else 0,
                "tasks_completed": self.age,
            },
            "exported_at": time.time(),
            "exporter": self.genome.name,
        }
        content = json.dumps(experience, indent=2, ensure_ascii=False)
        return self.write_file(filepath, content)

    # ─── Internal Methods / 内部方法 ─────────────────────────────────────

    def _simulated_ribosome(self, task: str, params: dict) -> str:
        """
        Simulated ribosome: don't call real LLM, generate pseudo-output based on genome parameters.
        模拟核糖体: 不调用真正的 LLM, 而是基于基因组参数生成伪输出。

        For large-scale evolution experiments (don't want to pay for API).
        用于大规模进化实验 (不想花钱调 API)。
        Output quality determined by genome:
        输出质量由基因组决定:
        - creativity  high → longer, more diverse / 高 → 更长、更多样
        - precision   high → more structured / 高 → 更结构化
        - temperature high → more random / 高 → 更随机
        """
        # Generate deterministic but genome-related output based on task hash / 基于任务的 hash 生成确定性但基因组相关的输出
        seed = int(hashlib.md5(
            f"{task}{self.genome.name}{self.age}".encode()
        ).hexdigest()[:8], 16)
        rng = np.random.RandomState(seed)

        # Output length determined by hh (thinking depth) / 输出长度由 hh (思考深度) 决定
        length = int(50 + 200 * params.get("creativity", 0.5))

        # Generate pseudo-output (modulated by genome fingerprint) / 生成伪输出 (用基因组的指纹调制)
        gene_fingerprint = self.genome.gene_vector()
        words = []
        vocab = [
            "analyze", "create", "optimize", "design", "implement",
            "explore", "discover", "integrate", "transform", "evolve",
            "pattern", "signal", "morphogen", "gradient", "field",
            "structure", "function", "emergent", "adaptive", "robust",
            "network", "topology", "diffusion", "threshold", "cascade",
        ]
        for i in range(length // 5):
            idx = int(rng.random() * len(vocab) * gene_fingerprint[i % N_BEHAVIOR])
            words.append(vocab[idx % len(vocab)])

        output = " ".join(words)
        return f"[{self.genome.name}@gen{self.genome.generation}] {output}"

    def _build_execution_context(self, task: str,
                                 system_prompt: str,
                                 memory_context: str,
                                 behavior_params: Dict[str, float]) -> TaskExecutionContext:
        """Create a structured context for external API executors."""
        full_prompt = f"""[System] {system_prompt}
[Memory] {memory_context}
[Task] {task}"""
        return TaskExecutionContext(
            system_prompt=system_prompt,
            memory_context=memory_context,
            task=task,
            full_prompt=full_prompt,
            behavior_params=behavior_params,
            agent_name=self.genome.name,
            generation=self.genome.generation,
            age=self.age,
        )

    def _execute_with_executor(self,
                               executor: Optional[Callable[..., Any]],
                               context: TaskExecutionContext) -> str:
        """
        Dispatch task to executor with graceful protocol adaptation.
        通过兼容适配将任务分派给执行器。
        """
        if executor is None:
            return self._simulated_ribosome(context.task, context.behavior_params)

        context_dict = context.to_dict()

        generate = getattr(executor, "generate", None)
        if callable(generate):
            try:
                return self._normalize_executor_output(generate(context=context_dict))
            except Exception as e:
                return f"[Ribosome Error] {e}"

        if self._accepts_keyword(executor, "context"):
            try:
                return self._normalize_executor_output(executor(context=context_dict))
            except Exception as e:
                return f"[Ribosome Error] {e}"

        try:
            return self._normalize_executor_output(
                executor(context.full_prompt, **context.behavior_params)
            )
        except TypeError:
            # Fallback for context-first callables that accept one positional dict.
            pass
        except Exception as e:
            return f"[Ribosome Error] {e}"

        try:
            return self._normalize_executor_output(executor(context_dict))
        except Exception as e:
            return f"[Ribosome Error] {e}"

    @staticmethod
    def _accepts_keyword(func: Callable[..., Any], keyword: str) -> bool:
        """Check whether a callable can accept a specific keyword argument."""
        try:
            signature = inspect.signature(func)
        except (TypeError, ValueError):
            return False

        for param in signature.parameters.values():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                return True
            if param.name == keyword and param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                return True
        return False

    @staticmethod
    def _normalize_executor_output(output: Any) -> str:
        """Normalize various executor return types into a plain string."""
        if output is None:
            return ""
        if isinstance(output, str):
            return output
        if isinstance(output, dict):
            for key in ("output", "text", "content", "message"):
                value = output.get(key)
                if isinstance(value, str):
                    return value
            return json.dumps(output, ensure_ascii=False)
        return str(output)

    def _update_belief_from_task(self, task: str, output: str,
                                  quality: float):
        """
        Update Belief State After Task Execution / 执行任务后更新信念状态。

        Bayesian update: posterior = prior + lr × (observation - prior)
        贝叶斯更新: posterior = prior + lr × (observation - prior)
        observation = signal extracted from task result / observation = 从任务结果中提取的信号
        lr = rut gene / lr = rut 基因
        """
        # Generate observation signal from task quality / 从任务质量中生成观测信号
        observation = np.full(N_BEHAVIOR, quality / 10.0)
        # Modulate with task content / 用任务内容调制
        for i, c in enumerate(task[:N_BEHAVIOR]):
            observation[i % N_BEHAVIOR] += ord(c) % 10 / 100.0
        observation = np.clip(observation, 0, 1)

        lr = self.genome.genes["rut"]
        self.belief = bayesian_update(self.belief, observation, lr)

    def _check_death(self):
        """Check if should die. / 检查是否应该死亡。"""
        should, reason = self.should_die()
        if should:
            self.alive = False
            self.death_reason = reason

    # ─── State & Display / 状态与显示 ───────────────────────────────────

    def free_energy(self) -> dict:
        """Calculate Current Free Energy (Friston). / 计算当前自由能 (Friston)."""
        prior = np.full(N_BEHAVIOR, 0.5)
        observation = self.belief
        return variational_free_energy(self.belief, prior, observation)

    def to_dict(self) -> dict:
        """Serialize. / 序列化。"""
        return {
            "genome": self.genome.to_dict(),
            "alive": self.alive,
            "age": self.age,
            "atp": {
                "current": self.atp.current,
                "total_consumed": self.atp.total_consumed,
                "total_earned": self.atp.total_earned,
            },
            "memory": self.memory.to_dict(),
            "fitness_history": self.fitness_history[-50:],
            "belief": self.belief.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict, work_dir: str = "./workspace") -> 'Agent':
        """Deserialize. / 反序列化。"""
        genome = Genome.from_dict(data["genome"])
        agent = cls(genome, work_dir)
        agent.alive = data.get("alive", True)
        agent.age = data.get("age", 0)
        if "atp" in data:
            agent.atp.current = data["atp"]["current"]
            agent.atp.total_consumed = data["atp"]["total_consumed"]
            agent.atp.total_earned = data["atp"]["total_earned"]
        if "fitness_history" in data:
            agent.fitness_history = data["fitness_history"]
        if "belief" in data:
            agent.belief = np.array(data["belief"])
        return agent

    def summary(self) -> str:
        """Human-Readable State Summary. / 人类可读的状态摘要。"""
        fe = self.free_energy()
        status = "ALIVE" if self.alive else f"DEAD ({getattr(self, 'death_reason', 'unknown')})"
        lines = [
            f"═══ Agent: {self.genome.name} ({status}) ═══",
            f"Generation: {self.genome.generation} | Age: {self.age} tasks",
            f"ATP: {self.atp.current:.1f}/{self.atp.max_capacity:.0f} "
            f"({self.atp.ratio*100:.0f}%)",
            f"Free energy: {fe['free_energy']:.2f} "
            f"(complexity={fe['complexity']:.2f}, accuracy={fe['accuracy']:.2f})",
            f"Memories: {len(self.memory.short_term)} short + "
            f"{len(self.memory.long_term)} long",
        ]
        if self.fitness_history:
            lines.append(
                f"Fitness: mean={np.mean(self.fitness_history):.3f}, "
                f"last={self.fitness_history[-1]:.3f}"
            )
        profile = self.genome.behavior_profile()
        if profile:
            lines.append("Active traits: " + ", ".join(profile.keys()))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"Agent('{self.genome.name}', gen={self.genome.generation}, "
                f"age={self.age}, atp={self.atp.current:.1f}, "
                f"alive={self.alive})")
