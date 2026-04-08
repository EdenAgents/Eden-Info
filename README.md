<div align="center">

# EDEN-INFO

### Information Theory x Artificial Life
### 信息论 x 人工生命

<p>
	<strong>When code learns to breathe, loops become lifelines.</strong><br />
	<strong>当代码开始呼吸，循环便有了脉搏。</strong>
</p>

<p>
	<em>Entropy is the night sky. Selection is the dawn.</em><br />
	<em>Memory is the river between them.</em><br />
	<em>熵是夜幕，选择是黎明，记忆是两者之间的河流。</em>
</p>

<p>
	<a href="#english"><strong>ENTER ENGLISH</strong></a>
	·
	<a href="#chinese"><strong>进入中文</strong></a>
</p>

</div>

```text
╭──────────────────────────────────────────────────────────────────╮
│  Sense -> Process -> Act -> Change Environment -> Sense Again   │
│  感知 -> 处理 -> 行动 -> 环境变化 -> 再感知                         │
╰──────────────────────────────────────────────────────────────────╯
```

> A small executable world where engineering structure wears a biological robe.
> The metaphor is poetic, the mechanics are measurable.

---

<a id="english"></a>

## English

### 1) What This Project Is

Eden-Info is a Python simulation sandbox for multi-agent behavior under resource constraints.
It combines:

- parameterized agents (called "genomes"),
- a colony-level scheduler and signal field,
- lightweight evolution loops across generations,
- information-theoretic scoring and accounting functions.

In plain engineering terms: this is a configurable agent-based system with stateful workers, shared communication medium, and iterative selection dynamics.

### 2) Why Keep the Biological Language?

Because it gives the system a narrative shape without hiding implementation details.

- "Genome" is a parameter vector.
- "ATP" is a compute budget.
- "Colony" is a multi-agent runtime.
- "Evolution" is repeated run-select-mutate cycles.

So the biology is not fake science decoration; it is a semantic layer over concrete code.

### 3) Quick Start

```bash
pip install -r requirements.txt
python main.py --demo
python main.py --gen 50
python main.py --analyze
```

Common CLI options:

- `--demo`: runs all modules in sequence.
- `--gen N`: runs evolution for N generations.
- `--analyze`: runs theory and genome analysis only.
- `--quiet`: reduces logs during evolution.

### 4) Architecture At A Glance

```mermaid
flowchart TD
	CLI[main.py\nCLI + demo orchestration] --> Engine[evolution.py\nEvolutionEngine]
	Engine --> Colony[colony.py\nColony runtime]
	Colony --> Agents[agent.py\nAgent nodes]
	Agents --> Genome[genome.py\nParameter system]
	Agents --> Theory[info_theory.py\nScoring / cost utilities]
	Colony --> Artifacts[workspace/*.json\nstate and history]
```

### 5) Runtime Logic

#### 5.1 Generation Loop (evolution.py)

For each generation:

1. Sample a small task set.
2. For each task, call `colony.metabolize(task)`.
3. Collect stats: population, fitness, diversity, connectivity, births/deaths.
4. Store `GenerationStats` in history.

#### 5.2 Tick Loop (colony.py)

Inside one `metabolize` tick:

1. Decay old signals in ECM.
2. Diffuse internal belief vectors over graph Laplacian.
3. Update roles via local inhibition heuristic.
4. Let each agent execute a role-prefixed task.
5. Emit new signals to ECM.
6. Apply death/reproduction decisions.
7. Return per-tick snapshot.

### 6) Core Module Responsibilities

| File | Responsibility | Engineering Summary |
|---|---|---|
| `main.py` | Entry and demos | CLI orchestrator and pipeline runner |
| `info_theory.py` | Math utilities | entropy/divergence/cost/threshold helpers |
| `genome.py` | Agent parameters | parameter catalog, mapping, mutation, crossover |
| `agent.py` | Stateful worker | task execution, budget, memory, lifecycle |
| `colony.py` | Multi-agent runtime | scheduling, signaling, role dynamics, graph metrics |
| `evolution.py` | Experiment engine | generation loop, stats, trend report |

### 7) Biology Terms -> Engineering Meaning

| Biological Term | Engineering Interpretation | Where Implemented |
|---|---|---|
| Genome | structured parameter dictionary | `Genome.genes` |
| Mutation | stochastic parameter perturbation | `Genome.reproduce()` |
| ATP | execution budget and resource cap | `ATP` class in `agent.py` |
| Memory consolidation | threshold-based persistence | `Memory.add_experience()` |
| Apoptosis | failure/retirement condition | `Agent.should_die()` + `_check_death()` |
| ECM | shared message/signal bus | `ECM.signals` |
| Morphogen diffusion | graph-based state smoothing | `Colony.diffuse_morphogens()` |
| Notch differentiation | anti-crowding role assignment | `notch_differentiation()` |
| Evolution | iterative run + selection + mutation | `EvolutionEngine.run()` |

### 8) What Gets Saved

After running demos or evolution, artifacts are written into `workspace/`:

- `evolution_history.json`: per-generation metrics.
- `colony_state.json`: full colony snapshot (agents, genomes, ATP, memory).
- `eve_experience.json`: exported single-agent experience package.
- `knowledge.txt`: simple text exchange artifact.

### 9) Design Notes

- The project values interpretability over raw benchmark performance.
- Most formulas are used as disciplined scoring heuristics, not strict scientific claims.
- The simulated ribosome path avoids external API cost while preserving comparative dynamics.
- The system is intentionally modular so executors, reward functions, and role logic can be replaced.

### 10) Limits and Honest Scope

This project is:

- a computational narrative with real code mechanics,
- a research playground for agent dynamics,
- a framework for experimenting with feedback loops.

This project is not:

- a biologically faithful wet-lab model,
- a proof of consciousness,
- a production-grade autonomous agent platform.

### 11) Reading Order

If you want to understand it quickly:

1. `main.py` (entry and control flow)
2. `agent.py` (single-agent lifecycle)
3. `colony.py` (multi-agent coordination)
4. `evolution.py` (iteration and reporting)
5. `genome.py` + `info_theory.py` (parameter and scoring foundations)

---

<a id="chinese"></a>

## 中文

### 1）这个项目到底是什么

Eden-Info 是一个 Python 多智能体仿真沙盒：

- 有参数化的 agent（以“基因组”命名），
- 有群体级调度与通信介质（ECM），
- 有按代迭代的运行与筛选，
- 有一套信息论风格的打分与成本函数。

如果用工程语言一句话概括：
这是一个“状态机 + 预算系统 + 群体调度 + 参数扰动迭代”的实验框架。

### 2）为什么保留生物隐喻

因为它不是空壳装饰，而是系统语义层。

- “基因组”对应参数向量；
- “ATP”对应计算预算；
- “群落”对应多 agent 运行时；
- “进化”对应循环执行与扰动筛选。

也就是说：叙事是文学性的，机制是工程性的。

### 3）快速开始

```bash
pip install -r requirements.txt
python main.py --demo
python main.py --gen 50
python main.py --analyze
```

参数说明：

- `--demo`：完整演示（理论 + 基因组 + agent + colony + evolution）。
- `--gen N`：运行 N 代进化实验。
- `--analyze`：只跑理论与基因组分析。
- `--quiet`：减少日志输出。

### 4）项目架构一眼看懂

```mermaid
flowchart TD
	CLI[main.py\n命令行与流程编排] --> Engine[evolution.py\n进化引擎]
	Engine --> Colony[colony.py\n群落运行时]
	Colony --> Agents[agent.py\n多个执行体]
	Agents --> Genome[genome.py\n参数系统]
	Agents --> Theory[info_theory.py\n打分与成本工具]
	Colony --> Artifacts[workspace/*.json\n运行产物]
```

### 5）核心运行逻辑

#### 5.1 代级循环（Evolution）

每一代执行：

1. 生成若干任务。
2. 对每个任务触发一次 `colony.metabolize(task)`。
3. 统计本代指标（种群、适应度、连通性、出生/死亡等）。
4. 写入历史序列。

#### 5.2 Tick 级循环（Colony）

一次 tick 内部步骤：

1. ECM 旧信号衰减。
2. 基于图拉普拉斯做信念扩散。
3. 基于局部抑制更新角色。
4. 每个 agent 执行任务。
5. 向 ECM 发射新信号。
6. 评估死亡与繁殖。
7. 返回本 tick 快照。

### 6）模块职责表

| 文件 | 主要职责 | 工程解释 |
|---|---|---|
| `main.py` | 入口与演示 | CLI 编排器 |
| `info_theory.py` | 理论函数库 | 熵/散度/阈值/成本工具 |
| `genome.py` | 参数定义与遗传 | 参数目录、映射、突变、交叉 |
| `agent.py` | 单体执行逻辑 | 执行、记忆、预算、生命周期 |
| `colony.py` | 群体协同逻辑 | 调度、信号、角色分化、图指标 |
| `evolution.py` | 多代实验控制 | 代循环、统计、报告 |

### 7）生物词与工程词对照

| 生物术语 | 工程语义 | 代码位置 |
|---|---|---|
| 基因组 | 参数字典 | `Genome.genes` |
| 突变 | 参数随机扰动 | `Genome.reproduce()` |
| ATP | 预算与资源上限 | `ATP` 类 |
| 记忆固化 | 阈值化持久化 | `Memory.add_experience()` |
| 凋亡 | 退出/淘汰条件 | `Agent.should_die()` |
| ECM | 共享信号总线 | `ECM.signals` |
| 形态素扩散 | 图上传播与平滑 | `Colony.diffuse_morphogens()` |
| Notch 分化 | 局部互斥角色分配 | `notch_differentiation()` |
| 进化 | 迭代运行与筛选 | `EvolutionEngine.run()` |

### 8）运行后会得到什么

`workspace/` 下主要产物：

- `evolution_history.json`：每代指标时间序列。
- `colony_state.json`：群落完整快照。
- `eve_experience.json`：单体经验导出包。
- `knowledge.txt`：文本知识交换样例。

### 9）设计哲学

- 先保证结构可解释，再追求复杂性能。
- 公式主要用于约束和打分，不是严谨生物学证明。
- 通过模拟执行器实现低成本可复现实验。
- 通过模块边界保留替换空间（执行器、奖励函数、角色机制都可插拔）。

### 10）边界说明

这个项目是：

- 一个可运行的系统叙事，
- 一个多 agent 动态实验台，
- 一个反馈闭环设计练习。

这个项目不是：

- 湿实验级别的生物模型，
- 意识证明工具，
- 生产级自治代理平台。

### 11）阅读建议顺序

建议按以下顺序读源码：

1. `main.py`（看总流程）
2. `agent.py`（看单体生命周期）
3. `colony.py`（看群体调度与拓扑）
4. `evolution.py`（看代级统计）
5. `genome.py` + `info_theory.py`（看参数与打分基础）

---

If API calls are straight lines, Eden-Info tries to be a loop:

Sense -> Process -> Act -> Change Environment -> Sense Again.

如果说普通调用像一条直线，Eden-Info 希望写成一个环：

感知 -> 处理 -> 行动 -> 环境变化 -> 再感知。
