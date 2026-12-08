# 赛艇静水赛道排班精排与艇型打散及清藻维护窗重排引擎设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：面向水上基地静水赛道的排班重排引擎，以 SQLite WAL 策略版本库、单趟数值稳健标准化、温度校准精排与分布外拒识、艇型滑窗打散与配额守恒、半开清藻维护窗剔除及哈希链台账构成完整排班决策链路。
- 目标场景：水上基地排班员在晨练与竞赛时段对 `1x`、`2x`、`4-`、`8+` 艇型及静水航道候选集进行安全评估、艇型均衡编排并避开清藻船与浮标检修作业窗口。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `coxswain_ctx_prep` | 解析艇型编码、侧风阵风、浮标间距与排班时段上下文 | `CLI rank` / `POST /api/context/prepare` | `src/rowing_lane_rank/coxswain_ctx_prep/service.py` | `tests/test_coxswain_ctx_prep.py` |
| `scull_welford_norm` | 侧风、浪花颠簸与浮标阻力 Welford 单趟标准化 | `POST /api/features/normalize` | `src/rowing_lane_rank/scull_welford_norm/service.py` | `tests/test_scull_welford_norm.py` |
| `regatta_safety_ranker` | 平移 LogSumExp 校准精排、自由能 OOD 拒识与批不变性推理 | `POST /api/lanes/rank` | `src/rowing_lane_rank/regatta_safety_ranker/service.py` | `tests/test_regatta_safety_ranker.py` |
| `shell_div_mixer` | 滑窗艇型防连片打散与最大余额配额守恒重排 | `POST /api/lanes/rank` | `src/rowing_lane_rank/shell_div_mixer/service.py` | `tests/test_shell_div_mixer.py` |
| `algae_maint_rerank` | 清藻船作业与浮标半开维护窗 `[maint_start_utc, maint_end_utc)` 剔除 | `POST /api/lanes/rank` | `src/rowing_lane_rank/algae_maint_rerank/service.py` | `tests/test_algae_maint_rerank.py` |
| `course_policy_vault` | SQLite WAL 乐观锁策略发布/回滚与 `config_hash` 失效广播 | `POST /api/policy/publish` / `POST /api/policy/rollback` | `src/rowing_lane_rank/course_policy_vault/service.py` | `tests/test_course_policy_vault.py` |
| `rowing_rank_ledger` | SHA-256 哈希链排班审计台账、篡改核验与原子 JSON 导出 | `GET /api/ledger/verify` / `POST /api/ledger/export` | `src/rowing_lane_rank/rowing_rank_ledger/service.py` | `tests/test_rowing_rank_ledger.py` |
| `regatta_eval_suite` | 离线 NDCG@k、MRR、艇型 ILD 多样性与维护窗零违例评测 | `CLI eval` / `POST /api/eval/run` | `src/rowing_lane_rank/regatta_eval_suite/service.py` | `tests/test_regatta_eval_suite.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 清藻船作业维护窗端点重合 | 前后紧邻时段或端点时刻被误判重叠或漏判 | 统一采用 UTC 半开区间 `[maint_start_utc, maint_end_utc)` 判定交集，端点刚好衔接视为无冲突 | `src/rowing_lane_rank/algae_maint_rerank/service.py` | `tests/test_algae_maint_rerank.py::TestAlgaeMaintRerank::test_half_open_boundary_adjacent_slots` |
| 艇型名额按比例整除余数舍入 | 各自四舍五入后总名额偏离排班槽位上限 | 采用 Hamilton 最大余额法并附带容量重分配与名额守恒断言 | `src/rowing_lane_rank/shell_div_mixer/service.py` | `tests/test_shell_div_mixer.py::TestShellDivMixer::test_largest_remainder_quota_conservation` |
| 并发提交或回滚赛道策略版本 | 陈旧客户端覆写已经生效的较新策略版本 | 在 SQLite WAL `BEGIN IMMEDIATE` 事务内比对 `expected_version`，不匹配即回滚并抛出版本冲突异常 | `src/rowing_lane_rank/course_policy_vault/service.py` | `tests/test_course_policy_vault.py::TestCoursePolicyVault::test_stale_expected_version_rejected` |
| 极端正负水文打分 Logits 溢出 | 直接计算 `exp(x)` 产生 `OverflowError` 或 `NaN` | 先减去局部最大值再计算平移 LogSumExp 与 Softmax，并与 50 位高精度 `Decimal` 参考核对 | `src/rowing_lane_rank/regatta_safety_ranker/service.py` | `tests/test_regatta_safety_ranker.py::TestRegattaSafetyRanker::test_extreme_logits_decimal_parity` |
| 大常数偏移或零方差水文序列 | 两趟减法灾难性抵消得负方差或恒定特征除零崩溃 | 采用 Welford 单趟在线归约更新均值与二阶中心矩，并将微小正保护项 `eps` 置于 `sqrt(var + eps)` 内部 | `src/rowing_lane_rank/scull_welford_norm/service.py` | `tests/test_scull_welford_norm.py::TestScullWelfordNorm::test_large_offset_and_zero_variance_stability` |
| 分布外恶劣水文或扁平低置信打分 | 未校准 Softmax 对异常状态输出虚假高置信度 | 结合温度缩放校准概率与 Helmholtz 自由能及特征范数双门限拒识异常航道 | `src/rowing_lane_rank/regatta_safety_ranker/service.py` | `tests/test_regatta_safety_ranker.py::TestRegattaSafetyRanker::test_helmholtz_ood_rejection` |
| 混批与单条查询推理尺度差异 | 跨查询混批统计量污染单条排班得分 | 推理阶段锁定已拟合 Welford 快照并逐查询独立前向计算，确保单条与混批结果误差 `<1e-6` | `src/rowing_lane_rank/regatta_safety_ranker/service.py` | `tests/test_regatta_safety_ranker.py::TestRegattaSafetyRanker::test_strict_batch_invariance` |
| 策略变更后下游复用旧缓存特征 | 策略参数或维护窗更新后仍命中旧排序与旧窗口缓存 | 计算规范 JSON SHA-256 `config_hash`，版本切换时同步广播失效下游缓存并拒绝哈希不匹配的旧缓存项 | `src/rowing_lane_rank/course_policy_vault/service.py` | `tests/test_course_policy_vault.py::TestCoursePolicyVault::test_policy_rotation_invalidates_downstream_caches` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`course_policy_vault` 的每次发布或回滚均在 `BEGIN IMMEDIATE` 事务中递增 `version_no` 并生成确定性 `config_hash`，`regatta_safety_ranker`、`algae_maint_rerank` 与 `rowing_rank_ledger` 仅接受与当前生效 `config_hash` 一致的缓存与记录。
- **排班守恒与窗口不变量**：`shell_div_mixer` 输出的各艇型名额之和恒等于目标可用名额上限；`algae_maint_rerank` 终排结果中所有航道均满足与清藻半开维护窗零时间交集。
- **审计链防篡改与原子落盘**：`rowing_rank_ledger` 通过 `prev_hash -> entry_hash` SHA-256 链串联每笔排班结果，并通过临时文件 + `os.fsync` + `os.replace` 原子导出 JSON 报告；当磁盘路径不可写时，存储层记录显式降级标记并安全切换至内存会话库。

## 5. 当前范围与运行边界
- 全工程仅依赖 Python 3.11 标准库，在离线 CPU 环境（含 Apple Silicon `linux/arm64` 与 `x86_64`）自足运行，不依赖第三方科学计算包或外部数据库服务。
- 已知非目标范围：不包含实时气象雷达遥测接入、多基地跨区域联邦调度以及图形前端页面渲染。
