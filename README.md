> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 赛艇静水赛道排班精排与艇型打散及清藻维护窗重排引擎 (`rowing_lane_rank`)

水上基地静水赛道排班与精排重排引擎，面向静水赛道排班员提供候选航道解析、水文风速 Welford 标准化、温度校准精排与自由能分布外拒识、单双人艇型（`1x` / `2x` / `4-` / `8+`）滑动窗打散与最大余额配额守恒、清藻船及浮标半开维护窗 `[maint_start_utc, maint_end_utc)` 剔除、SQLite WAL 乐观锁策略版本库以及 SHA-256 哈希链审计台账。

## 核心特性

- **Python 3.11 纯标准库实现**：零第三方运行时依赖，原生兼容 Apple Silicon (`linux/arm64`) 与无外网容器环境。
- **8 个物理独立领域子包**：
  - `coxswain_ctx_prep`：解析艇型、侧风阵风、浮标间距与排班时段上下文，隔离畸形字段与非有限测量值。
  - `scull_welford_norm`：单趟 Welford 在线均值/方差标准化，避免大常数偏移相消与零方差除零。
  - `regatta_safety_ranker`：平移 LogSumExp/Softmax（相对 50 位 `Decimal` 基线误差 `<1e-6`）、Helmholtz 自由能 OOD 拒识与严格批不变性推理。
  - `shell_div_mixer`：滑窗防连片打散与 Hamilton 最大余额法艇型配额守恒重排。
  - `algae_maint_rerank`：清藻船作业与航道浮标半开 UTC 维护窗 `[maint_start_utc, maint_end_utc)` 剔除重排。
  - `course_policy_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁（`expected_version`）的策略发布/回滚与 `config_hash` 缓存失效广播。
  - `rowing_rank_ledger`：SHA-256 哈希链排班台账、篡改校验与原子 JSON 导出（临时文件 + `fsync` + `os.replace`）。
  - `regatta_eval_suite`：离线 NDCG@k、MRR、艇型列表内多样性 ILD 与维护窗零违例核验。

## 快速启动

### 本地 CLI 与单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m rowing_lane_rank.cli demo
PYTHONPATH=src python3 -m rowing_lane_rank.cli degraded
```

### HTTP JSON API 服务

```bash
PYTHONPATH=src python3 -m rowing_lane_rank.server --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build -d
curl -s http://localhost:22116/healthz
docker compose down --remove-orphans -v
```

## 主要 API 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 服务存活检查与当前生效策略版本/哈希 |
| `GET` | `/routes` | 全部 HTTP API 路由清单 |
| `GET` | `/api/policy/active` | 查询当前生效的赛道排班策略 |
| `POST` | `/api/policy/publish` | 乐观锁（`expected_version`）发布新策略并广播失效 |
| `POST` | `/api/policy/rollback` | 乐观锁回滚至指定历史策略版本 |
| `POST` | `/api/context/prepare` | 解析并校验静水赛道排班上下文与候选航道 |
| `POST` | `/api/features/normalize` | 执行 Welford 水文风速单趟标准化 |
| `POST` | `/api/lanes/rank` | 执行完整精排、艇型打散、清藻维护窗剔除并记入台账 |
| `GET` | `/api/ledger/verify` | 校验 SHA-256 哈希链台账完整性 |
| `POST` | `/api/ledger/export` | 原子导出审计台账 JSON |
| `POST` | `/api/eval/run` | 运行离线基准评测（NDCG@k / MRR / ILD / 维护窗零违例） |
