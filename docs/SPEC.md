# 规格契约 · `craft_fair_rank`

## 1. 模块输入输出与 DAG 依赖边界

模块间保持严格有向无环（DAG）依赖，跨子包导入只允许经过 `__init__.py`、`contracts.py` 或 `service.py`：

1. `booth_attr_bundler`：无内部业务子包依赖。接收摊位档案与游览上下文，输出带有效掩码的 `BundledBoothBatch`（`batch=1` 与带 `is_padding=True` 填充样本的 `batch=N` 提取结果逐样本精确相等）。
2. `visit_score_calib`：无内部业务子包依赖。对非填充有效槽位执行 max-shifted LogSumExp/Softmax、温度缩放校准（最小化 ECE）与自由能 OOD 拒识。
3. `fair_quota_registry`：依赖 `core.fair_state_store`。管理 WAL 门类配额版本、CAS 乐观锁及 Hamilton 最大余额法整数槽位守恒分配。
4. `closing_window_boost`：依赖 `core.fair_state_store`、`fair_quota_registry.contracts`、`fair_quota_registry.service`。执行临闭摊位 Sigmoid 倒计时提权与多规则确定性优先级仲裁。
5. `stroll_repeat_guard`：依赖 `core.fair_state_store`、`booth_attr_bundler.contracts`。维护游客曝光记忆，计算 IPS 位置纠偏与疲劳衰减因子，并安全处理空曝光/零转化分桶。
6. `craft_spacing_opt`：依赖 `booth_attr_bundler.contracts`、`visit_score_calib`、`fair_quota_registry`、`closing_window_boost`、`stroll_repeat_guard`。执行滑动窗品类打散与配额约束重排。
7. `market_rank_journal`：依赖 `core.fair_state_store` 及上述各模块公开服务门面，持久化重排不变量、安全离线指标（空正样本返回显式码）与单批/填充批一致性对账。

## 2. 核心数学公式与数值不变量

- **Hamilton 最大余额配额守恒**：给定各门类权重 $w_c$ 与总槽位数 $S$，先取向下基数 $q_c = \lfloor S \cdot w_c / \sum w \rfloor$，再按余数降序（平局按门类编码字典序）补齐剩余 $S - \sum q_c$ 个槽位，严格满足 $\sum_c \text{slots}_c = S$。
- **温度缩放与自由能 OOD 拒识**：$p_i = \text{softmax}(z / T)_i$，自由能 $E(z) = -T \cdot \text{logsumexp}(z / T)$；当 $E(z) > \tau_{\text{ood}}$ 时触发 `OOD_BOOTH_REJECTED`。
- **Batch Invariance**：任何交叉统计均显式屏蔽 `is_padding=True` 槽位且不跨样本污染特征统计量，`batch=1` 与 `batch=N`（含任意数量填充位）有效输出误差 `< 1e-6`。
- **临闭倒计时 Sigmoid 提权**：对可达摊位（`closing_in_min >= walk_min + buffer_min`），紧迫度增益 $\sigma(k \cdot (m_0 - \text{remaining}))$。

## 3. 退化与拦截原因码

| 原因码 | 触发场景 |
|---|---|
| `STALE_QUOTA_VERSION` | 配额版本推进或更新时 `expected_version` 与 WAL 当前版本冲突 |
| `OOD_BOOTH_REJECTED` | 摊位得分分布自由能超出 OOD 阈值，拒绝高置信误排 |
| `UNREACHABLE_BEFORE_CLOSING` | 步行耗时加浏览余量大于摊位闭市倒计时，无法赶到 |
| `BOOTH_CLOSED_OR_SOLDOUT` | 摊位已收摊或手工材料已售罄 |
| `EMPTY_RELEVANT_SET` | 评测集无关联正样本或曝光日志无正向点击 |
| `QUOTA_CAP_DEFERRED` | 该手作门类已达本轮 Hamilton 配额上限或滑动窗间隔受限 |
