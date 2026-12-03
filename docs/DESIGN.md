# DSH Memory — 系统设计

本文档描述 `memory-system` 的架构、接口契约，以及**与原始设计方案不一致之处**。实现代码在 `memory_system/`，测试在 `tests/`（298 项，全部通过）。

> 目标 Agent 是 DeepSeek Harness，但核心不依赖 DSH：没有任何 `memory_system.*` 模块 import `@deepseek-ai/*`。宿主接入通过 `memory_system/adapters/turns.py` 定义的端口完成。

---

## 1. 总体结构

```
                    宿主 (DSH / 其他 Agent)
                            │  适配器 (仅接口)
                   ┌────────▼─────────┐
                   │ adapters/turns.py│  NormalizedEvent / TurnContext / ProjectResolver
                   └────────┬─────────┘
                            │
                   ┌────────▼─────────┐
                   │  system.py       │  MemorySystem —— 唯一门面
                   │  MemorySystem    │
                   └────────┬─────────┘
      ┌──────────┬──────────┼───────────┬─────────────┬──────────────┐
      ▼          ▼          ▼           ▼             ▼              ▼
   L0          L1           L2          L3                      maintenance
anchors.py  (接口)      l2.py       l3.py                   maintenance.py
 指针      外部实现   episodic    retrieval.py
                       decay
                        └────────┴───────────────────────┘
                            storage.py (SQLite + FTS5 + vec0)
                            embedding.py / cache.py / text.py
```

**分层原则**：每一层可独立构造与测试。L2 与 L3 在*行为*上互相引用（L3 边引用 L2 情节作为证据，L2 情节可携带 L3 上下文），但在*构造*上互不依赖 —— `EpisodicMemory` 与 `SemanticMemory` 各自 `build`，事后再交叉链接。这是 L2/L3 能被单独测试的原因。

### 各层职责

| 层 | 模块 | 职责 | 删除策略 |
|---|---|---|---|
| L0 | `anchors.py` | 会话锚点（指针，**不含原文**） | 不可删 |
| L1 | — | 工作记忆，由宿主维护 | 会话结束即消失 |
| L2 | `l2.py` | 情景记忆，Ebbinghaus 衰减 | 降权，**永不物理删除** |
| L3 | `l3.py`, `retrieval.py` | 语义图，双时间轴；只做 fast-path 事实查找 | 关闭有效区间，保留历史 |
| 技能 | `l4.py`, `project_skills.py` | 程序性技能定义与文件读写（技能本体是 `SKILL.md`，不入库） | 目录移进 `.retired/` |

---

## 2. 存储选型

**单文件 SQLite（WAL）**，而非设计文档中的 Postgres + Neo4j + Redis + Git。

理由：
- 记忆系统运行在 Agent 进程内，是嵌入式组件，不是独立服务；
- 跨层事务是真实需求 —— 一次 `remember()` 同时写 L2 情节、L3 边、证据链接、变更审计，必须原子；
- FTS5（全文）+ `sqlite-vec`（向量）覆盖了两类检索；图遍历因数据量级（千级节点）用递归 CTE 足够；
- 零运维：一个文件，可备份、可迁移、可随项目内网同步。

代价（**已知且不可消除**）：单写入者。因此所有后台任务（`maintenance.py`）都必须是**分批、幂等、可与读并发**的，不能假设高写入并发。见 D1。

向量后端：优先 `sqlite-vec` 的 `vec0` 虚表；不可用时自动退化为纯 Python 精确扫描（`backend: "exact"`），功能完整、只是慢。已由 `tests/test_degradation.py::test_exact_scan_fallback` 覆盖。

**例外：程序性技能是文件。** 模型生成的技能（项目级 `<repo>/.agents/skills`、全局级 `~/.agents/skills`）不进入这个库：DSH 的原生技能目录会把它们变成会话技能，人和别的工具读同一个文件，换 harness 也不失传。库里只留一条 L2 创建审计记录；`l4_skills` 表已随 L4 登记层一并删除，旧库再打开时自动丢弃。

嵌入维度在数据库首次创建时写入 `meta.embedding_dim`，此后换模型会直接报错而不是静默产生垃圾相似度 —— 换模型等于重建库。

---

## 3. 接口契约

### 3.1 门面：`MemorySystem`

宿主只需要认识这一个类。

| 方法 | 用途 | 调用时机 |
|---|---|---|
| `ensure_project(project_id, ...)` | 注册/刷新项目 | 会话开始 |
| `remember(...)` | **一次写入 = 1 个情节 + N 条事实** | 一轮对话结束后 |
| `recall(query, project_id=...)` | 混合检索（fast / auto） | 提问时 |
| `explain(edge_id=...)` | 追溯 L3 → L2 → L0 | 用户问"凭什么" |
| `run_maintenance(...)` | 后台批处理 | 定时器 |
| `stats(project_id)` | 可观测性 | 诊断 |

`remember()` 把"一次发生的事"和"由此得出的结论"绑在同一个事务里，这是**溯源完整性的来源**：图上不存在没有 L2 情节支撑的断言。

### 3.2 L2 契约

```python
L2.add(*, project_id, summary, importance, event_type, participants,
       outcome, session_key, anchor_id, content_key, meta) -> Episode
L2.search(query, *, project_ids, k, include_dormant, include_archived,
          include_superseded, event_types, since, until, reinforce) -> list[EpisodeHit]
L2.reinforce(memory_ids, amount) -> int
L2.refresh_states(limit) -> dict
```

- 强度：`S = S0 · importance · (1 + β·ln(1+access_count))`，`R = exp(-Δt/S)`
- 打分：`score = similarity · (floor + (1-floor)·R)`
- 状态：`active ≥ 0.30`，`dormant ≥ 0.05`，`archived` 以下
- 去重：内容哈希 + `content_key` + 向量三重判据，命中即 return 既有 id
- **状态判定在检索时实时计算**，不读 `state` 缓存列。`state` 列只是批量刷新的物化结果，可能滞后数小时；用它过滤会让已衰减的记忆回魂。

### 3.3 L3 契约

```python
L3.add_fact(project_id, FactInput(...)) -> EdgeDecision(status, reason, edge, conflict, closed_edge_ids)
L3.edges_of(entity_id, *, relation, current_only, at) -> list[Edge]
L3.history(target_id=None, *, involved_entity_id=None) -> list[dict]
L3.provenance(target_id) -> {"episode_ids": [...], "anchor_ids": [...]}
L3.retract_dependents(launch_key, absent_tools) -> list[str]
```

写入期校验（**写时校验，不在检索时校验**）：

| 校验 | 处理 |
|---|---|
| 关系未注册 | `rejected / unknown_relation` |
| 端点类型不符 | `rejected / type_constraint` |
| 基数=1 且已有当前边 | `closed`（关闭旧边，保留历史） |
| 引用的 episode id 不存在 | `rejected / needs_evidence`（证据链无所指即拒绝；悬空 id 会静默削弱所有证据比较） |
| 完全无证据的新断言 | 默认放行 —— 手写/导入边合法地没有来源（与检索侧 `edge_lost_its_sources` 口径一致）；严格宿主设 `L3Config.require_evidence=True` 后才 `rejected / needs_evidence` |
| 证据更弱 | `rejected / weaker_evidence`（附双方证据强度） |
| 形成环 | `rejected / cycle` —— 环在**单一关系内**判定（`is_a`/`causes`/`part_of` 混合链不是任一关系的环）；已声明的 `inverse` 关系以反方向参与图遍历 |
| 完全重复 | `duplicate`（提升置信度） |
| 冲突且策略为 `defer` | `disputed`（两条都标记争议） |

双时间轴：`valid_from/valid_to`（世界何时如此）与 `recorded_at`（我们何时得知）。`edges_of(at=...)` 查询"某时刻为真"。

三元组唯一索引强制"重开一条已关闭的边"时复用旧行、覆盖其区间 —— 因此旧行的
世界态（`valid_from`/`valid_to`/置信度/证据 episode）以 `prior` 快照保留在
`l3_changes` 的 `edge.created` 审计明细里，历史不会被改写。

### 3.4 技能契约

技能**没有库层契约**：定义只存在于 `SKILL.md`，读写都走 `project_skills` 的文件护栏。

```python
project_skills.create(root, definition, *, name) -> SkillFile
project_skills.discover(root) -> list[SkillFile]
project_skills.resolve(root, reference) -> SkillFile
project_skills.retire(root, name) -> SkillFile
```

**唯一的使用路径**是 DSH 自己的技能目录：项目技能 `<repo>/.agents/skills/<name>/SKILL.md`，全局技能 `~/.agents/skills/<name>/SKILL.md`。模型用原生 `skill` 工具加载，人和别的工具读同一个文件。桥接只提供 `skill.create` / `skill.list` / `skill.get` / `skill.index` / `skill.retire`。

**作用域**：只有 `project` 与 `global`。创建与退役全局技能都需要用户明确同意：宿主先从 `ask_user_question`（问题 id `dsh-memory:skill-scope`）取得真实答复，才给桥接传 `host_approved=true`；该标记由宿主签字，模型无法自我声明。

**以下 L4 机制已移除**（连同 `skills.py` / `maturity.py` / `governance.py` / `SkillRegistry` 与 7 张 `l4_*` 表）：

- 三级渐进披露与注意力预算（索引 / 明细 / 完整定义）——DSH 的技能目录本身就是索引，重复渲染只会让同一技能看起来像两个；
- 技能打分匹配（`0.4·intent + 0.3·prereq + 0.2·semantic + 0.1·success`）——没有调用方；
- 轨迹采集、成熟度评估、候选审核、跨项目提升、`SkillArchive` 备份池——没有宿主接线，表恒空；
- 执行台账 `l4_runs`（`skill.run`）——写过真实内容（例如某技能为何多出第 5b 步），但没有任何读取方，用户确认直接删除，不保留内容。

---

## 4. 与原始设计方案的差异

以下是实现中发现的原方案与实际不符、或按原方案无法正确工作的地方。

### D1 · 存储：单库 SQLite，而非四套存储

见 §2。取舍：放弃多写入者并发，换来嵌入式零运维与跨层事务。**建议**：若将来需要多进程同时写，应改为"单写入者队列 + 只读副本"，而不是换数据库。

### D2 · DSH 没有 `project_id`

`SessionHeader` 只有 `id / cwd / parentSession / origin / agentPreset`。原设计假设会话自带项目 id，**实际不存在**。

实现方式：`ProjectResolver` 从 `cwd` 推导，并**优先用 git remote**（`git@github.com:acme/web.git` → `acme-web`），这样同一仓库的不同 checkout 落到同一项目；只有拿不到 remote 时才退化为路径 slug。**建议**：DSH 若将来暴露项目标识，适配器只需替换 resolver。

### D3 · "检索中迭代改写" 不能调用模型

原设计的 deep path 含"多轮 LLM 改写查询"。在检索路径里调用模型会让延迟不可控、成本不可预测，且违反"fast path < 200ms"。

实现为**本地确定的子查询展开**：从种子实体出发，按已注册关系生成结构化子查询（`head --rel--> ?`、`? --rel--> tail`），无模型调用。若确需语义改写，应在**写入期**离线生成候选改写并缓存，而不是检索期现算。

**结局：该机制整体已删除。** 改写只在 deep path 里被调用，而 deep path 从唯一的工具入口不可达（见 D9）。

### D4 · 扩散激活用 PPR 代替 BFS

原设计的逐跳 BFS 在同一子图上反复扩展，代价随跳数指数增长且难以设预算。改为带重启的 PageRank（`α=0.15`，节点上限 400），单次迭代成本可控，且天然按重要性排序。已实测 deep path p50 13ms（预算 2000ms）。

**结局：PPR 已删除。** 它的输出总被丢弃（D9），且线上图谱平均度只有 1.03，多跳扩展没有可去之处。

### D5 · "LLM 自动生成技能正文" 改为轨迹挖掘

原设计让模型读历史后直接写技能。问题是模型会**编造**从未执行过的步骤，而技能的价值恰恰在于"被验证过的可复现序列"。

改为 `maturity.py`：只从真实执行轨迹中归纳，五个条件全部满足才产出 `candidate`，且**未经用户审核不可执行**。这是"诚实的技能"与"看起来像技能的幻觉"之间的分界。

**结局：轨迹归纳已删除。** 宿主从未采集轨迹，五个条件永无输入，`l4_trajectories` / `l4_candidates` 恒为空。现在的做法是模型把**已经跑通**的步骤直接写成 `SKILL.md`，并由 `skill_create` 的工具描述约束门槛。

### D6 · token 预算必须本地估算

宿主不提供 server-side tokenizer。用保守的本地估算（CJK 按字、拉丁按 4 字符/token，取上界），宁可少放内容也不超预算。已在 `test_budget_never_exceeded` 中锁定。

### D7 · L0 是接口，不是实现

DSH 插件拿不到任意会话原文，因此锚点**可存、可传，但系统无法解引用或验证**。`AnchorRegistry` 只保证 `(session_key, seq)` 单调可排序。消费方必须把锚点当不透明指针。这是能力边界，不是遗漏。

### D8 · L1 完全交给宿主

工作记忆是上下文窗口本身，系统不复制一份。L2 写入的时机由宿主决定（通常一轮结束）。

### D9 · deep path 与社区摘要整体删除

deep path（PPR 扩散、社区摘要、确定性重写）本来只在 `mode="deep"` 时可达，但唯一的工具入口 `memory_recall`（`dsh-memory-plugin/tools.js`）从不传 `mode`，桥接层默认 `auto`；路由结果是 `point` 时仍会走 fast，而 PPR 产出的 `facts` 在融合阶段因为没有 fast 侧对应项被**直接丢弃**。也就是说这条路径写了很多、读不到结果。线上图谱也证实没有必要：645 个实体、331 条边、平均度 1.03，社区检测产出 16 个语义上无意义的簇。

结论：整条 deep path 与 `communities.py`、`l3_communities` 表一并删除。路由仍然计算 `point / relational / global / temporal`，但只作为 `RoutePlan.reasons` 记录，不再改变执行路径。

### D10 · 技能登记层整体删除

`SkillRegistry` / `skills.py` / `maturity.py` / `governance.py`、7 张 `l4_*` 表、轨迹采集与候选审核、跨项目提升、`SkillArchive`、执行台账 `l4_runs` 全部移除。原因是它们没有读取方：插件不采集轨迹，表恒为空，台账只有 `skill_run` 写入而没有任何统计或退役决策消费它。技能的唯一定义回到 `SKILL.md`，唯一的索引回到 DSH 自己的技能目录。

### D11 · 召回改为证据森林（GraphMemix），取代重排取 top-K

论文把“选哪些记忆”建模为**查询条件的证据森林优化**：节点是记忆，边是记忆之间的可信关系，
两者都是决策变量，目标为 `max Σp_i(q) − λΣc_e(q) − κ·m(S,F)`。它反对的正是原来的做法 ——
按相似度独立排序后截取 top-K，会浪费名额在近重复上，同时漏掉措辞不同但能补全上下文的证据。

这与本系统原来的 `Retriever.search` 冲突，因此重构了召回：

| 论文组件 | 本实现 | 说明 |
|---|---|---|
| 多视图 `s_i(q)` | L2 向量 kNN ∪ FTS5，max 合并 | 本来就有两路 |
| `E_schema` | `l2_links` 的 `same_session` / `consecutive` | 已有数据 |
| `E_sem` 互为 kNN | **新增**（池内，`candidate_graph._add_semantic_edges`） | 原来完全缺失 |
| 节点验证器 `v_i`（LLM） | `evidence.structural_support` | 见下方 D11.1 |
| ECV 角色 + `s_inc`（LLM） | `evidence.role_for_edge` / `incremental_support` | 见下方 D11.1 |
| 两阶段求解 | `forest.select`（原有实现，未改） | 已正确 |
| §A.5 序列化 | `serialize.serialize` | 新增 |

**D11.1 · 为什么用结构信号替代两次 LLM 调用。** 论文的 `p_i` 和 `w_e` 来自节点验证器与
ECV 两次 listwise 模型调用，那是离线评测里的成本；这里的召回在**每次工具调用**的路径上。
所以默认用已录制的结构化信号（多视图相似度、链接类型、相似度差、时间邻近）替代，
并把模型判定留成 `evidence.ModelVerifier` 协议作为注入点。代价是保守：算不出的角色一律
不给正收益（`irrelevant`），宁可少收一条，也不让冗余证据进来把森林做得比 top-K 更差。

**D11.2 · 常量不是调出来的，是解出来的。** 四个容易搞反的地方写在这里：

1. `κ=0.12` 必须高于“仅由扩展到达”的节点效用。纯结构节点（`s=0`，支撑取
   `anchor_support_ceiling=0.62`）效用上界实测 0.1136 < κ（最坏情况：锚点相似度 1.0 ×
   `same_session` 上限 0.9 → 支撑 0.593），否则这类节点自己能过 κ，边的记账就没有意义了。
2. 一条边是否能把节点**采纳**进已有链，把 `B_e = κ − λc_e` 代回后是
   `p_x − κ + B_e = p_x − λ·c_e` —— **κ 抵消**。所以判据是 `p_x ≥ λ·c_e`（`evidence.can_adopt`），
   不是 `B_e > 0`。Kruskal 用 `B_e` 筛边，节点能不能搭上这条边是另一个判断。
3. 由 2 推出：`λ=0.1` 时只有 `c_e ≤ 0.714`（即 `w ≥ 0.49`）的边能采纳纯结构节点，
   所以 `corroboration` 的 `s_inc` 下限取 0.6（`w=0.54`）而不是 0.5（`w=0.45`，会失效）。
4. **扩展节点的支撑必须落在 `[floor, ceiling]` 区间里，不能是一个常数，也不能无上界。**
   这是实测踩出来的，两个方向都会坏（见 D11.6）：无上界时子节点 `p` 会越过 κ、自己成为独立链，
   求解器为省一个槽位把锚点丢掉，结果 `edges: []`；只乘 `(1−α)` 时又永远被 `max(floor, …)`
   夹到同一个值，退化成 D11.6 的第 2 条。`ceiling` 由 `p<κ` 反解得到，不是试出来的。

**D11.3 · 冗余抑制必须在选择之前，且不能级联。** 角色门控只拦住“把两条近重复用正边连起来”，
但两条近重复**各自**都能过 κ，求解器会把它们当两条独立链一起收下。所以加了
`evidence.suppress_redundant`：按互为 kNN 的语义边把种子聚成冗余簇，**每簇只留一个代表**。
第一版是“逐个和已保留的比较”，在模板化语料上会级联（A~B、B~C → 整个会话塌成一条），
把 8k 库的召回从 20 条压到 4 条；现版本用并查集聚簇、且**不抑制扩展节点**（它是被关系
说服进来的，不是池子自身的冗余）。

**D11.4 · 仍保留 top-K 逃生口。** `legacy_topk=true` / `forest=false` 走旧路径，用于在同一个库上
做 A/B。`memory.recall` 的 bridge 会读 `forest` / `legacy_topk` / `forest_k` 三个键 ——
**原来的 bug 正是这些键没人读**，`SearchOptions.forest` 永远是 `False`，选择器从未运行。

**D11.5 · 规模。** 候选图被 `seed_l=24 / expand_h=1 / candidate_m=48` 钉死，与库大小无关；
实测 500→8000 条（16×）时图构建耗时基本不变，召回总耗时 30→67 ms 的增量全部来自播种的
向量 kNN。池内两两余弦用 numpy（可选），不可用时退回纯 Python，两者结果一致性有测试覆盖。

**D11.6 · 接线接通之后，又踩了四个“算术上永远不触发”的坑。** 这一条是本设计最重要的教训：
`forest=False` 那个 bug（选择器根本没跑）修好之后，森林**看起来**在跑，其实仍然始终退化成
按效用取点。四个坑都属于“代码执行了，但机制在算术上不可能被触发”，只有把中间量打出来才看得见：

1. **扩展节点的 `s_i` 被硬编码为 0。** `candidate_graph` 里扩展节点建节点时写死
   `similarity=0.0`，注释还挺自信地说“这正是森林要恢复的低分证据”。但论文 Eq. 3 的
   `s_i(q)=max_u sim(h(q),h(u))` 是对**每个候选**定义的。`s=0` 时 `α·s+(1−α)·v` 里的第一项永远缺失，
   扩展节点的效用全挤在一个sub-κ值上，森林无法在“种子”和“结构性上下文”之间做任何比较。
   修法：传入 query，用节点自身向量与 query 算余弦。实测 40 次真实 query、28 条已验证边，
   修复前 `expanded_selected=0 edges=0`；修复后能选出链。
2. **`role_for_edge` 把“分数极小的节点”和“分数恰好为 0 的节点”判成相反结论。**
   原来用 `n_sim > 0.0` 分流：恰好等于 0 时由锚点背书（正确），等于 0.0007（同一件事，
   只是算过余弦的浮点残留）时走 `min(a_sim, n_sim)` 分支，直接被判 `irrelevant` 丢边。
   实测一条 same-session 邻居因此 `role=irrelevant, w=0`，上下文永远恢复不了。
   修法：用 `near_zero = n_sim <= relevant_similarity * 0.05` 统一两条路径。
3. **扩展节点的支撑无上界时，子节点会“反噬”锚点。** 第一版取
   `v_i = anchor_similarity · anchor_weight`，完美锚点(1.0)+可靠链接(0.9) 得到支撑 0.9 → `p=0.197 > κ`。
   子节点于是能自己开一条链，求解器为省槽位**丢掉锚点**，结果是“恢复到了记忆，但 `edges: []`、
   锚点不在结果里”——比没恢复更糟，因为它看起来成功了。修法：支撑上限由 `p<κ` 反解
   （`anchor_support_ceiling=0.62`）。
4. **冗余抑制会把“某个子节点唯一的锚点”抑制掉，把孩子吊死。** 四个近似重复种子聚成一簇只留一个，
   赢家按检索顺序选，恰好选掉了唯一持有 same-session 链接的那个种子；子节点 `p<κ` 又没了边可搭，
   于是永远选不出来。修法：簇内胜出者按 `(-效用, -锚定的子节点数, -链接强度, 检索序)` 排序，
   **有证据负载的种子优先**，且同级时 same_session 压过 consecutive。

由此得出的通用判据：**“森林退化成 top-K”不会报错，只会静默。** 判据是
`forest.verified_edges > 0` 且 `edges` 非空；只断言“某条记忆出现在结果里”会被上面第 3 条骗过。
`tests/test_forest_recall.py` 里的三个回归测试分别钉住第 1、3、4 条。

**D11.7 · 用 hash 向量库测不出森林的效果，必须用语义向量。** 本机实际库
（`C:\Users\fuqia\.dsh\memory\memory.db`）走的是 `hash` 退化 provider，向量余弦只有 0.25–0.47、
没有语义，词法视图在批内 bm25 打平时又统一给 0.9，于是 24 个种子相似度**完全相同**，
top-k 由 memory id 决定。在这种库上森林必然退化成按 id 取点，这**不能**用来判森林的成败。
`tools/bench_forest_scale.py` 只测规模形状（耗时/池子上界），不测质量；
质量验证要用带语义的 provider（`CallableEmbedding`）构造“与 query 无关但与锚点同会话”的样本，
观察 `edges>0 / components<items / via_anchor` 是否成立。

**D11.8 · 语义库上的对照测量仍未通过，森林的优势尚未成立（2026-12-02 测得）。**
按 D11.7 的要求做了语义库测量（`tools/measure_forest_semantics.py`，8 个独立库，
详见 `docs/FOREST-SEMANTIC-MEASUREMENT.md`），结果是 **8/8 个库都不满足结构判据**，
`via_anchor` 恒为 0。原因不是接线，而是效用标定的量纲：种子 `p_i≈0.89`、被结构找到的
节点 `p_i≈0.095`、单条边增益 `B_e=κ−λ·c_e≈0.058`。**同基数下**把一个种子换成一个桥接
节点净变化 `−0.738`，所以只要 `k` 真正生效，森林在数学上必然选择纯种子集合。

因此：**不得对外宣称森林优于 top-K**，`SearchOptions.forest=True` 目前只能表述为
“已接线的默认路径”，不是“已验证更优的默认路径”。另外 `k` 需收口为最终节点数上限——
目前目标值随节点数单调上升，`trimmed_by_budget` 实际在替求解器做选择。

**D11.9 · 调 p_i 的标定无解，真正的杠杆是容量与种子宽度（2026-12-03 测得）。**
按 D11.8 的待办做了标定对照实验（`tools/compare_forest_calibration.py`，12 个语义库，
详见 `docs/FOREST-CALIBRATION-EXPERIMENT.md`），结论推翻了 D11.8 里“重做 p_i 标定”
这个方向：

采纳一个节点的目标函数变化是 `(p_x−κ)+B_e = p_x − λ·c_e`（κ 抵消），
同时系统要求扩展节点 `p_x < κ`。两个条件给出采纳窗口 `λ·c_e ≤ p_x < κ`，
而“挤掉一个种子”需要 `p_x > p_seed − λ·log(w) ≈ 0.83`——**与 `p_x < κ = 0.12`
相差约 7 倍，在当前账目结构下不可能跨越**。`p_x < κ` 是防止“子节点自成链、锚点
被挤掉”的正确约束，不能为了这一个行为去破坏它。

实测印证：`tau` / `delta` / `lam` / `ceiling` 全部调参后 `via_anchor` 从 3.0 升到 7.6，
但被选中的桥接节点恒为 1.8 个——边验证更多了，链没有被选入。`kappa 0.12→0.05`
反而让采纳窗口关闭（`λ·c_e=0.062 > 0.05`），结构判据降到 0/12。

**唯一有效的杠杆是座位**：结构进入只看容量，不看打分。`k=6` 时种子占满座位、
桥接节点为 0；`k=12` 起为 1；`k=16` 为 3。把 `seed_l` 24→8 后，`k=6` 即有 3 条
桥接记录被选入，**12/12 满足结构判据**且 `orphan=0`、锚点全部保留。

因此 D11.8 的待办应改写为：**调整容量与种子宽度（`seed_l` 与 `k` 必须成对决策）**。
**D11.10 · 单独缩小 `seed_l` 会掉召回，D11.9 的“降到 8–12”建议已撤回（2026-12-03 测得）。**
按 D11.9 的待办测了代价（`tools/measure_seed_width.py`，16 个语义库/格，
详见 `docs/SEED-WIDTH-RECALL.md`），两个口径必须分开看：**pool recall**（金标有多少进了
种子池，这是天花板）与 **delivered recall**（金标有多少进了最终选择）。

- pool recall 在 `24→16` 之间断崖（61%→16%）：池里有 22–23 条同分记录，砍到 16 就把
  `neighbour` 全切光。`direct` 在所有宽度下恒为 100%。
- delivered recall **非单调**：k=4/6 时 `seed_l=24` 最好（16–20%），`seed_l=4` 只在
  k=8（预算接近池大小时）反超到 49%；中间值 6–16 **全线更差**（10–11%），是最坏区间。

结论：**不要无条件把 `seed_l` 降到 8–12**——常见紧预算下召回从 16–20% 掉到 10%，
而结构没有补上缺口。`seed_l` 必须与 `k` 成对决策。当前默认 `seed_l=24` 在常见预算下是安全的。

**D11.11 · “种子数压到不超过 k 一倍”实测同样掉召回，耦合已放弃（2026-12-03 测得）。**
D11.10 最后一句提的方向已实现并测量，结论是**错的**，代码已 `git checkout` 回滚、未提交。
实现为 `effective_seed_limit(cfg, budget) = clamp(budget*2, 8, cfg.seed_l)`，即
`SEED_FLOOR=8`、`SEED_PER_BUDGET=2`，并把 `seed_limit` 一路传进 `seed_pool`。同一套
16 语义库对比 delivered recall：

| `k` | baseline（`seed_l=24`） | coupled | Δ | `neighbour` 命中 |
|---|---|---|---|---|
| 4 | 16.2% | 10.0% | **−6.2pp** | 10 → 0 |
| 6 | 17.5% | 10.0% | **−7.5pp** | 12 → 0 |
| 8 | 26.9% | 10.6% | **−16.2pp** | 27 → 1 |
| 10 | 29.4% | 20.0% | **−9.4pp** | 31 → 16 |

`bridged` 在两种配置下**恒为 0**。根因有两层：`SEED_FLOOR=8` 让紧预算下带宽退到 8，
正好落进 D11.10 记的 mid-width 6–16 死区；而 `budget*2` 在 k=4/6 只给 8/12，远小于 24，
等于同时吃下 24→16 的 pool recall 断崖**和** mid-width 惩罚。

结论：缩短种子换结构座位这条路**行不通**——结构收益恒为 0，召回代价却是确定的。
“`seed_l` 与 `k` 成对决策”的正确含义是**种子宽度不得低于 D11.10 实测最优的 24**，
而不是把种子压向 `k`。若将来要让结构在紧预算下有座位，只能从别处腾容量
（例如提高 `reader_max_items` 或让结构节点与种子共用同一条 reader 配额而不挤掉种子），
不能靠压 `seed_l`。默认值保持不变。

---

## 5. 性能实测

1200 条 L2 情节 + 114 个实体 + 237 条边，Windows / Python 3.14：

| 路径 | p50 | p95 | max | 预算 |
|---|---|---|---|---|
| fast path | 5.4 ms | 5.7 ms | 13.5 ms | 200 ms |

（deep path 与 `prepare_turn` 两行已删除：两个路径都不再存在。）

**森林召回（`tools/bench_forest_scale.py`，合成库，Windows / Python 3.14）：**

| 库存量 | 森林 p50 | legacy p50 | 候选池 | 图构建 | 返回条数 |
|---|---|---|---|---|---|
| 500 | 16.5 ms | 2.5 ms | 38 | 4.9 ms | 10 |
| 2000 | 20.5 ms | 4.7 ms | 35 | 4.4 ms | 10 |
| 8000 | 39.0 ms | 18.1 ms | 27 | 5.6 ms | 10 |

读法：**图构建与候选池都不随库增长**（池子被 `candidate_m=48` 钉死），森林相对 legacy 的
固定开销约 14 ms（500 条时 16.5 vs 2.5），主要是多一次宽 kNN 播种（森林要多一条
`expand`/池内 kNN 的路）。库长 16× 时森林从 16→39 ms，增量几乎全在播种的向量 kNN 上 ——
legacy 同一阶段也从 2.5→18 ms，所以这不是森林引入的成本。返回条数稳定在 10，不随库膨胀。
（这张表只说明**规模形状**，不说明召回质量；质量的判据见 D11.7。）

合成库的绝对数字不能当真实效果证据（模板化语料使近重复占比过高）；它的用途是看**形状**，
即“随库增长是否退化”。真实效果要在完整数据集上测，见 D11 的说明。

写入：1200 条 L2 情节 0.87s；237 条 L3 边 0.04s。

**首次调用成本**：jieba 构建前缀词典约 440ms、`sqlite-vec` 模块注册约 100ms。两者都在 `MemorySystem.__init__` 里预热（`text.prewarm()` + `VectorIndex.warm()`），因此第一轮对话的检索不会踩到 400ms 的坑。

> 一个实现细节值得记录：`jieba.cut()` 返回**惰性生成器**，词典是在迭代时才构建的。预热必须 `list(...)` 消费它，否则只是把成本推后。实测这一步把首次 tokenize 从 302ms 降到 0.1ms。

---

## 6. 已知局限

1. **哈希嵌入只有词法能力（默认后端）。** 默认 `HashEmbedding` 零依赖、可复现，但无法理解同义改写。生产环境应使用 `embedding_preset="qwen3"`（Qwen3-Embedding-0.6B，1024 维），见 §6.1。
2. **单写入者。** 见 D1。
3. **L3 只做 fast-path 事实查找。** 没有多跳推理、没有社区摘要、没有查询改写；稀疏图上这些能力本就没有输入。
5. **无跨库同步**。多机协作需要额外的复制层，当前未实现。
6. **`retract_dependents` 按 `launch_key` + 缺失工具匹配**，属于启发式；若观测上下文记录不全会漏判，宁漏不误删。

### 6.1 嵌入模型选型与降级策略

推荐 **Qwen3-Embedding-0.6B**（1024 维）。理由：

| 维度 | 值 | 对本系统的意义 |
|---|---|---|
| 维度 | 1024 | 与默认配置一致，切换零成本 |
| 体积 | 0.6B / ~1.2GB | 可与 Agent 同机运行 |
| 多语言 | MTEB 多语均分 64.88 | 记忆内容中英混排 |
| 代码检索 | MTEB-Code 75.41 | 大量标识符、路径、工具名 |
| 上下文 | 32K | 技能定义全文可一次编码 |

同尺寸对照：`bge-m3` 多语均分约 57（维度同为 1024，可同价替换）；
`nomic-embed-text` 更快但中文明显偏弱，不推荐用于中英混排记忆；
`Qwen3-Embedding-4B/8B` 分别为 69.45/70.58，比 0.6B 高约 5 分但体积大 7–13 倍，
建议先用 0.6B 在真实数据上测命中率再决定。

**启动探测**：`MemorySystem` 打开时对 HTTP 端点做一次真实嵌入调用，校验可达性、
维度、非零向量与有限值（NaN/inf 一律视为退化 —— NaN 会在相似度截断时变成 1.0，
即用"完美匹配"撒谎，读路径对非有限分量一律取中性值）。策略由 `EmbeddingConfig.on_unavailable` 控制：

| 策略 | 行为 |
|---|---|
| `warn`（默认） | 记录到 `memory.probe`，照常打开；但**写入会明确失败**并说明原因，不会静默丢失记忆 |
| `raise` | 拒绝打开 |
| `fallback` | 降级为哈希后端，**仅当库中已有向量时改为报错** |

`warn` 之所以不让写入静默通过：记忆系统最坏的失败不是崩溃，而是**看起来写成功了
但没存下来**。端点不可达时 `DegradedProvider` 直接抛 `ProviderError`，附带修复
建议，且事务未提交、不会留下半条数据。

`fallback` 的限制同样是刻意的：把两种模型的向量混在一个空间里，比启动失败更糟 ——
相似度会静默失真，而记忆系统没有外部信号能发现这件事。

探测在**打开路径**上，因此做了双重限时：先用一个共享截止时间的 TCP 可达性检查
（0.75s，覆盖所有解析到的地址族），再做一次真实请求。实测端点不可达时打开耗时
从 4.9–10s 降到 0.8–1.3s。这一步是必须的 —— `urllib` 会依次重试每个地址族且
timeout 按次生效，`localhost`（解析出 v4+v6）在防火墙静默丢包时要耗 2 倍超时。
已由 `tests/test_embedding.py` 的启动延迟用例守住。

**换模型 = 重建，不是改配置**。`change_embedding()` 逐层重算全部向量；维度变化
必须显式 `allow_redimension=True`（vec0 表宽固定）。已在 `tests/test_embedding.py` 覆盖。

**部分失败不声明完成**。`embedding_fingerprint` 是"库内全部向量已属于新空间"的声明，
只在逐层重算**零错误**时写入；部分失败时保持不声明，`needs_reembed()` 继续返回
True，重跑即可收敛 —— 否则一个混合向量空间会从此静默失真，而系统没有任何外部
信号能发现。`embedding_dim` 则始终如实反映物理索引（索引已重建或未变）。

---

## 7. 目录

```
memory_system/
  __init__.py      公开 API
  system.py        MemorySystem 门面
  config.py        全部可调参数
  storage.py       schema / Store / 事务
  vectors.py       vec0 或精确扫描
  embedding.py     嵌入提供方
  cache.py         嵌入 LRU
  text.py          分词 / 关键词 / token 估算
  anchors.py       L0
  l2.py            L2
  l3.py            L3 图
  retrieval.py     路由标记 / fast path / RRF
  summary.py       全局工作摘要 / 项目每日工作记录 / 用户画像
  project_files.py 项目每日工作记录与规则文件（`.agents/memory/<YYYY-MM-DD>.md` / `.agents/rules`）
  l4.py            技能定义校验与规范化（SkillDefinition / Step）
  project_skills.py 技能文件的创建 / 发现 / 退役（`.agents/skills`）
  maintenance.py   后台批处理（只剩衰减）
  errors.py        错误类型
  bridge.py        stdio JSON 协议桥（`python -m memory_system --serve`，DSH 插件的子进程）
  adapters/
    turns.py       宿主端口（NormalizedEvent / TurnContext / ProjectResolver）
    dsh.py         DSH 接口桩（未实现，仅记录绑定点）
tests/             298 项
```

**digest 的遗忘承诺**：digest 是宿主唯一注入提示词的路径，因此它与检索遵守同一条
遗忘规则 —— 带 `forgotten_at` 的情节不进入材料。restore 后记忆随之回到 digest 候选池。
已由 `tests/test_summary.py` 锁定。

**只有一份全局工作摘要**：宿主不再生成“当前项目摘要”。全局摘要覆盖所有项目，只记录
已经做过的工作（实现、修复、迁移、已落地的决定与结果），不写经验教训、偏好或未来计划。
预算（300–3000 字）作为**生成指令**写入提示词：预算大时模型展开更多工作项与细节，
预算小时只写每个项目的结论；`commit` 原样保存模型输出，不做按预算截断。

**项目工作记录文件**：每个项目在 `root_path` 下维护 `.agents/memory/<YYYY-MM-DD>.md`，一天一份，
由 L2 工作记录按 UTC 日期派生，记录该项目那天做过的工作，不进入召回或全局摘要。日期取记录本身的
UTC 日（与文件里的 `HH:MM` 时间戳一致），因此同一个 checkout 在任何机器上派生的文字完全相同；
本地 UTC+8 的 00:30 记录属于前一个 UTC 日，这是刻意的稳定性，不是笔误。项目首次被解析（`projects`）、
`project.context` 首次访问，以及每次记忆写入/编辑/遗忘/恢复、全局摘要提交后都会刷新；内容变化的
文件先写 `.tmp` 再 `os.replace`，没变化的文件不重写，单日最多 300 条，较早的日子各自保留；
写失败被隔离，不影响记忆写入。

一天一文件是为了可导航：diff 能指出变化的是哪一天，一年的工作不会长成一个无上限的文件，
提示词路径也能只显示最近几天而不必读全史。位置从仓库根挪进 `.agents/`：同为生成物，放在
agent 约定目录里比在仓库根丢一个文件更整洁，且项目可以选择忽略或跟踪它而不必再动布局。

清理只删可证明是生成物的文件：写入成功后，上一版布局的单文件 `.agents/memory/MEMORY.md` 与
更早的仓库根 `DSH_MEMORY.md` 会被删除，但只限带 `<!-- dsh-memory:project-summary -->` 标记的
（没有标记的同名文件可能是用户手写内容，保留不动）。某个项目曾经记录过、现在已没有活动记录的
那一天，其日文件才删除；本项目从未记录过的那一天的日文件保留不动——项目 id 可能因后加的
git remote 而漂移，同一个 checkout 里另一个 id 的记录不能被一次派生吞掉。

**项目规则文件**：用户对项目的约定、规则、限制写在 `.agents/rules/<name>.md`，一条规则一份
markdown，`name` / `description` / `metadata.title` 在 frontmatter，正文是规则本身。规则是
**要求**而不是做过的工作，因此不写数据库、不进 L2/L3、不进摘要；模型通过 `rule_add`
（桥接 `rule.write`）写入，同名文件不覆盖（要改就编辑文件，历史留在版本库里）。会话首次
装配提示词时，插件通过 `project.context` 读记忆摘录（`.agents/memory/` 的日文件，最新一天在前，
合计 ≤1200 字）与全部规则（≤2400 字 / 12 条）注入锚点，因此模型开局就带着项目上下文，而不必先
手动找文件。
