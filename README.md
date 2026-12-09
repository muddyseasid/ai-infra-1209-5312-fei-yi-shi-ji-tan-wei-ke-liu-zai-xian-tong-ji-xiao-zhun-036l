> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# craft_fair_rank — 非遗市集摊位推荐精排与品类打散出摊时段重排引擎

面向非遗文创市集导览服务与运营排班台的纯 Python 3.11 标准库精排重排引擎，围绕手作门类配额守恒、临闭摊位倒计时提权、温度校准与 OOD 拒识、去曝光疲劳及滑动窗品类打散输出游览终排单。

## 架构与模块职责

- `booth_attr_bundler`: 组装非遗摊位多维特征与游客游览上下文，支持 `batch=1` 与含填充槽位 `batch=N` 严格一致的特征掩码提取。
- `visit_score_calib`: 实现 max-shifted Softmax/LogSumExp（稳定处理 `±500` logits）、温度缩放 ECE 校准、能量 OOD 拒识及单批/填充批一致性校验。
- `fair_quota_registry`: 基于 SQLite WAL + CAS 乐观锁管理手作门类配额与闭市时段版本，并以 Hamilton 最大余额法保证整数配额严格守恒。
- `closing_window_boost`: 计算临闭摊位 Sigmoid 倒计时紧迫度提权，并按显式优先级仲裁闭市淘汰、非遗大师提权与避雨兜底规则。
- `stroll_repeat_guard`: 记录游客摊位曝光台账，计算 IPS 位置纠偏与指数曝光疲劳抑制权重，安全处理全负或空曝光历史。
- `craft_spacing_opt`: 在 Hamilton 门类配额上限与滑动窗间隔约束下执行融合重排，保持异构分值尺度不变性与批推理等价性。
- `market_rank_journal`: 编排端到端精排重排流水线，记录配额守恒、滑动窗间隔及单批/填充批对齐不变量至 WAL 审计日志。

## 快速运行

```bash
# 运行标准游览精排重排演示（输出 JSON）
PYTHONPATH=src python3 -m craft_fair_rank.cli demo

# 运行脏分布与不变量检验演示（含 OOD 拒识、Hamilton 余数守恒、批不变性对比）
PYTHONPATH=src python3 -m craft_fair_rank.cli degraded

# 启动标准库 HTTP API 服务（默认端口 18412）
PYTHONPATH=src python3 -m craft_fair_rank.server --host 0.0.0.0 --port 18412

# 运行单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## HTTP 路由清单

- `GET /healthz`: 服务存活与 WAL 状态检查
- `GET /routes`: 路由清单
- `GET /api/quotas/editions`: 查询门类配额与闭市时段版本
- `POST /api/quotas/register`: 注册配额与时段版本（含 Hamilton 整数守恒与 CAS）
- `POST /api/quotas/promote`: 推进配额版本状态（CAS 乐观锁）
- `POST /api/calib/score`: 执行温度缩放校准、OOD 能量拒识与批不变性评分
- `POST /api/rank`: 执行完整非遗摊位精排、临闭提权、疲劳抑制与滑动窗打散重排
- `GET /api/journal/entries`: 查询精排审计日志与守恒核验记录
