# 赛艇静水赛道排班与重排引擎技术规格 (`docs/SPEC.md`)

## 1. 数据契约与规范化单位

### 1.1 艇型标准枚举 (`shell_class`)
合法标准艇型集合为 `{"1x", "2x", "4-", "8+"}`：
- `1x`：单人双桨（别名 `single`, `1x_scull`, `单人双桨`）
- `2x`：双人双桨（别名 `double`, `2x_scull`, `双人双桨`）
- `4-`：四人单桨无舵手（别名 `four`, `coxless_four`, `四人单桨`）
- `8+`：八人单桨有舵手（别名 `eight`, `8_plus`, `八人有舵`）

### 1.2 航道水文气象特征向量
每条候选航道输入以下实数特征：
- `crosswind_mps` (`float`)：横风风速（米/秒），有效范围 `[-35.0, 35.0]`
- `water_chop_mm` (`float`)：静水表面浪高波动（毫米），有效范围 `[0.0, 500.0]`
- `buoy_drag_coeff` (`float`)：航道浮标与水草阻力系数（无量纲），有效范围 `[0.0, 5.0]`
- `buoy_spacing_m` (`float`)：航标纵向间距（米），合法范围 `[5.0, 50.0]`
- `base_affinity` (`float`)：赛艇队与该航道的历史适配基础分

### 1.3 时间窗规范
- 所有排班时段与清藻船维护时段统一归一化为 UTC Epoch 秒与 ISO-8601 UTC 字符串（支持 `Z` 与显式偏移如 `+08:00`）。
- 排班时段与维护时段均定义为**左闭右开半开区间** `[start_utc, end_utc)`，要求 `start_utc < end_utc`。
- 两半开区间 `[s1, e1)` 与 `[s2, e2)` 相交当且仅当 `s1 < e2 and s2 < e1`。

## 2. 核心数学公式与数值容限

### 2.1 Welford 单趟标准化 (`scull_welford_norm`)
对特征序列 $x_1, \dots, x_n$ 执行在线更新：
$$\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \quad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$$
方差与安全标准差：
$$\sigma^2 = \max\left(0, \frac{M_{2,n}}{n - \text{ddof}}\right), \quad \sigma_{\text{safe}} = \sqrt{\sigma^2 + \varepsilon}, \quad z_i = \frac{x_i - \mu_n}{\sigma_{\text{safe}}}$$
其中稳定保护项 $\varepsilon = 10^{-12}$ 置于根号内部。在大常数偏移（如均值 $10^5$ 叠加 $10^{-4}$ 扰动）与全常数输入下均保持有限无 `NaN/Inf`。

### 2.2 平移 LogSumExp、温度校准与自由能拒识 (`regatta_safety_ranker`)
给定对数概率向量（Logits）$z = (z_1, \dots, z_m)$ 与温度参数 $T > 0$：
$$z' = \frac{z}{T}, \quad m = \max_i z'_i$$
$$\text{LogSumExp}(z') = m + \ln\sum_{i=1}^m \exp(z'_i - m)$$
$$p_i = \exp(z'_i - \text{LogSumExp}(z'))$$
- **数值精度容限**：在包含 $\pm 500$ 极端 Logits 的测试输入上，相对 50 位精度 `Decimal` 参考实现的最大绝对误差满足 $\text{atol} < 10^{-6}$。
- **Helmholtz 自由能 OOD 判定**：
  $$E(z) = -T \cdot \text{LogSumExp}(z / T)$$
  当 $E(z) > \tau_{\text{energy}}$ 或标准化水文特征向量的 $L_2$ 范数 $\|x_{\text{norm}}\|_2 > \tau_{\text{z}}$ 时，判定为分布外危险航道并标记 `ood_rejected = true`。
- **批不变性容限**：单查询单独推理与多查询异构长度混批推理输出误差 $< 10^{-6}$。

### 2.3 Hamilton 最大余额法艇型配额 (`shell_div_mixer`)
给定总排班名额 $K$ 与各艇型目标比例 $r_c$（$\sum_c r_c = 1$）：
1. 计算精确配额 $q_c = K \cdot r_c$，初始分配 $a_c = \lfloor q_c \rfloor$；
2. 剩余名额 $R = K - \sum_c a_c$ 按余数 $q_c - a_c$ 降序逐一补齐，受限于各艇型真实候选上限 $\text{cap}_c$；
3. 若某艇型候选不足出现冗余名额，则按余数与剩余容量循环再分配，保证在 $\sum_c \text{cap}_c \ge K$ 时严格满足 $\sum_c a_c = K$。

### 2.4 离线评测指标 (`regatta_eval_suite`)
- $\text{NDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$（当 $\text{IDCG}@k = 0$ 时返回 `0.0` 并记录 `NO_RELEVANT_LABELS` 状态，绝不发生 `0/0` 异常）。
- $\text{MRR}$：首个相关航道倒数排名的均值。
- $\text{ILD}$（艇型列表内多样性）：排序列表相邻及成对航道中不同 `shell_class` 的成对比例，并核验最大连续同艇型连片长度。

### 2.5 训练批次准入与稳健基准版本 (`training_batch_admission`)

面向“雨后全湖风浪抬升 + 浅岸轻艇道局部异常”场景，为每个训练批次产出**准入名单**与**内容寻址基准版本**。

**观测身份与幂等去重**
- 每条浮标观测可带 `observation_id`；内容身份为 `tba-content-v2` 紧凑摘要（字段长度前缀 + 特征值原生 double 打包 + SHA-256）。无 `observation_id` 时以 `OBS-<content_hash前16位>` 为键。
- 批次内相同内容身份的重复行计 `DUPLICATE_OBSERVATION`，只保留首条；持久化层 `training_observation_dedup.content_hash` 为主键 `INSERT OR IGNORE`，跨批/跨进程重复补传不重复计入。
- 批次身份：显式 `batch_id` 优先，否则由配置 + 有序内容摘要派生 `BATCH-<fp16>`；`training_batch_registry` 以 `batch_id` 与 `batch_fingerprint` 双查找识别重放，重放返回同一报告/版本且 `receipt.replayed=true`。

**稳健湖况共识（仿射不变）**
对每个特征 $f$ 的全部唯一有效观测计算中位数 $c_f=\operatorname{med}(x)$、MAD $m_f=\operatorname{med}(|x-c_f|)$ 与高斯一致尺度
$$s_f = 1.4826\,m_f,$$
当 $s_f=0$ 时依次回退 IQR/$1.349$、平均绝对偏差；全常数特征取 $s_f=0$ 且 $z\equiv 0$。中位数/MAD 满足 $c(ax+b)=a\,c(x)+b$、$s(ax+b)=|a|\,s(x)$（$a>0$ 时即 $a\,s(x)$），故 robust-z
$$z_{i,f}=\frac{x_{i,f}-c_f}{s_f}$$
对**单位换算（乘正数）与整体平移（加常数）严格不变**，下游安全精排名次随之不变（容差 $<10^{-9}$）。

**单道异常隔离（双门限）**
1. 以全湖（全部唯一观测）稳健统计量计算每条观测的 $L_2$ robust-z $\rho_i=\sqrt{\sum_f z_{i,f}^2}$。
2. 每道取该道观测的特征中位数构造道级共识偏差 $\rho_{\ell}=\sqrt{\sum_f ((c_{\ell,f}-c_f)/s_f)^2}$；当 $\rho_{\ell}>\tau_{\text{lane}}$（默认 `4.0`）时该道判 `LOCAL_LANE_ANOMALY`，本道全部观测不进入准入基线。
3. 非异常道内 $\rho_i>\tau_{\text{obs}}$（默认 `6.0`）的单条尖峰计 `LOCAL_OBSERVATION_ANOMALY` 并剔除。
4. 发布基准在**准入名单**上以同一稳健估计器重拟合，版本号
$$\text{baseline\_version} = \text{``BL-''} + \operatorname{sha256}(\text{canonical}\{\text{method},\text{algorithm},\text{features},\text{config},\text{batch\_fingerprint},\text{admitted\_count},c,s\})[:16].$$
被隔离道仍按发布基准打分，其大 $|z|$ 会被 `regatta_safety_ranker` 的 `OOD_EXTREME_HYDRO_STATE` 门限拦截——异常只影响本道，不会被当天水面“洗白”。

**评分单与一致性**
- `build_training_score_sheet` 将稳健基准适配为 `WelfordStatsSnapshot`（`mean=center`、`safe_std=scale`），复用 `RegattaSafetyRankerService` 输出确定性 `LaneScoreRow`（z、自由能、校准置信、OOD 原因、名次）。
- 同批重跑/重复补传返回完全相同的 `admission`、`score_sheet`、`baseline_version` 与 `schedule_results`（运行期 `cache_hit` 遥测在批次评分投影中剔除）。
- 十万条观测热路径 `run_admission_kernel` 为单趟累积 + C 级排序归约，无逐行 dataclass/JSON 开销；`cli bench` 对比常规多遍物化基线 `naive_canonical_baseline`，验收门限 `speedup >= 1.20`（单趟耗时低两成）且 `tracemalloc` 峰值内存比与隔离子进程 VmHWM 比均 `<= 1.5`。

## 3. 退化原因码与冲突错误码
| 代码 | 模块 | 触发条件 |
|---|---|---|
| `INVALID_SHELL_CLASS` | `coxswain_ctx_prep` | 无法映射至 `{1x, 2x, 4-, 8+}` |
| `NON_FINITE_METRIC` | `coxswain_ctx_prep` | 指标为 `NaN`、`Inf` 或非数值 |
| `INVALID_BUOY_SPACING` | `coxswain_ctx_prep` | 浮标间距不在 `[5.0, 50.0]` 米区间 |
| `INVALID_TIME_WINDOW` | `coxswain_ctx_prep` / `algae_maint_rerank` | 时间戳格式非法或 `end_utc <= start_utc` |
| `OOD_FREE_ENERGY_REJECTED` | `regatta_safety_ranker` | Helmholtz 自由能高于门限或扁平低置信分布 |
| `OOD_EXTREME_HYDRO_STATE` | `regatta_safety_ranker` | 标准化水文风速特征范数超出安全范围 |
| `ALGAE_MAINT_OVERLAP` | `algae_maint_rerank` | 排班时段与清藻船半开作业窗存在交集 |
| `BUOY_MAINT_OVERLAP` | `algae_maint_rerank` | 排班时段与浮标维护半开窗存在交集 |
| `STALE_POLICY_VERSION` | `course_policy_vault` | 提交或回滚的 `expected_version` 与当前生效版本不一致（HTTP 409） |
| `LEDGER_CHAIN_TAMPERED` | `rowing_rank_ledger` | SHA-256 `prev_hash` 或 `entry_hash` 核验失败 |
| `NO_RELEVANT_LABELS` | `regatta_eval_suite` | 查询相关标注集合为空 |
| `DUPLICATE_OBSERVATION` | `training_batch_admission` | 批次内相同内容身份的重复浮标观测，仅首条计入 |
| `NON_FINITE_FEATURE` / `MISSING_FEATURE` | `training_batch_admission` | 训练观测特征为 NaN/Inf/布尔或缺失 |
| `INVALID_LANE_ID` / `INVALID_OBSERVATION_PAYLOAD` | `training_batch_admission` | 观测行缺少 `lane_id` 或不是 JSON 对象 |
| `LOCAL_LANE_ANOMALY` | `training_batch_admission` | 道级 robust-z 共识超门限，单道局部异常隔离，本道不进入准入基线 |
| `LOCAL_OBSERVATION_ANOMALY` | `training_batch_admission` | 非异常道内单条观测 robust L2-z 超观测门限 |
| `MISSING_OBSERVATIONS` / `NO_ADMITTED_OBSERVATIONS` | `training_batch_admission` | 批次无有效唯一观测，或全部被门限剔除 |
| `UNKNOWN_BASELINE_VERSION` | `training_batch_admission` / `pipeline` | `rank --baseline-version` 引用的 `BL-` 版本/批次在版本库中不存在 |
| `INVALID_ADMISSION_CONFIG` | `training_batch_admission` | 准入门限/特征列表配置非法（非正数、空特征等） |
