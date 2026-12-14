# bangdream-predict

BanG Dream! 国服活动档线预测。最终模型为 **原条件曲线 `conditional-curve-v1`**。开场满 24 小时、有足够的实测档线后，模型从最近一次共同观测推算各档每半小时的累计分数，直到结算。发布权重随仓库提供。[最终权重](saved_models/conditional-curve.npz) · [模型与验证结果](docs/conditional-curve.md)

## 启动服务

在项目根目录执行以下命令。

```bash
pip install -r requirements.txt
python serve.py
```

服务监听 `0.0.0.0:8000`。查询国服 328 期 1500 档的示例如下。

```bash
curl http://127.0.0.1:8000/health
curl 'http://127.0.0.1:8000/predictions/328?server=3&tier=1500'
```

`/health` 返回加载的模型版本和权重 SHA-256。预测响应中的 `history` 是每次起报时预测的结算分。活动进行中，`latest_slice.prefix_curve` 给出从最新锚点到结算的逐半小时预测。活动结束后 `latest_slice` 为 `null`。历史只使用各次起报时已发布的分数。服务按需下载数据，并每半小时刷新活跃活动。模型权重、算法缓存版本和原始观测共同决定可复用的预测缓存。

## 线上活动日程和档线

服务优先从 SpeedTracker 的 `/api/events` 获取活动类型、各服日程和角色。旧接口或缺失的资料由 Bestdori 补齐，接口异常时保留本地已知日程。开始时间和结束时间按同一服务器成对读取。角色所属乐队从本地缓存读取，首次运行或发现新角色时才请求 Bestdori。

用逗号分隔的 `SPEEDTRACKER_URLS` 指定多个实例，按从左到右的顺序尝试。未配置时沿用 `RANKING_API_BASE_URL`，默认使用公共 SpeedTracker。例如在本机部署了一个实例时可以运行以下命令。

```bash
SPEEDTRACKER_URLS=http://127.0.0.1:5519,https://grp-speed-backend.starfreedomx.top python serve.py
```

在线条件曲线从 `/api/tracker/data` 读取实测档线。重定向、空档线、无效响应、赛中超过 45 分钟未更新或缺少结算点时会尝试下一实例，然后才尝试 Bestdori 和 HHWX。离线训练下载保留多源合并。每档最近一次尝试和当前快照的来源分别见 `datasets/raw/_fetch_reports` 与 `datasets/raw/_merge_reports`。

开打不足 24 小时、缺少必要观测或没有可用预测时，预测接口返回 HTTP 404。国服开打时间遵循 `data.raw.get_start_at`，通常为北京时间 15 点。日程中的公开时间可能早于开打时间。

## 数据、复现与验证图

下面两步下载国服档线，按固定活动清单生成 `datasets/joint_v2_through_328.h5`。已有冻结快照可直接用于回放。数据源后续补录可能改变重建结果。

```bash
python download_data.py --start_event 226
python generate_joint_h5.py
```

在训练服务器上运行以下命令，可用训练集的 79 场活动拟合原条件曲线。默认输出 `outputs/conditional-curve/conditional-curve.npz`。默认服务始终加载 `saved_models/conditional-curve.npz`。

```bash
python train.py --model-type conditional-curve
```

以下命令用发布权重回放验证集，生成 `outputs/viz_test/index.html`。每张图含实际走势、各次预测的结算分、代表起报时刻的整段预测及结算偏差。

```bash
python visualize.py
```

国服 322–328 七场历史验证中，从满 24 小时开始逐半小时起报，500 档结算误差为 **3.97%**，1500 档为 **8.40%**。对应整段曲线误差为 **1.55%** 和 **2.12%**。[活动划分](data/splits/cn_type_balanced_through_328_v3.json) · [结算标签](data/splits/cn_verified_finals_through_328.json) · [评分口径](docs/conditional-curve.md)

兼容原逐档 MoE 的入口为 `python train.py --model-type moe`，已有调用可通过 `MODEL_PATH=saved_models/moe.keras python serve.py` 显式加载旧权重。

## 许可证

[MIT License](LICENSE)。外部数据的版权与使用条件归其提供方。
