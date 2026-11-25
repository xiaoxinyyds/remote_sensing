# 缺测协议与生成器 v1

日期：2026-11-08。配置：[missing_v1.json](../configs/missing_v1.json)，绑定统一协议v1.1。核心文件：`src/oatf/data/missing_schedule.py`；接入：`missing_dataset.py`、`collate.py`、`loaders.py`。

## 场景定义

| 场景名 | 操作 |
|---|---|
| none | 完整可用观测 |
| random_keep_75/50/25 | S2随机保留75%/50%/25%，数量向上取整且非空源至少保留1帧 |
| block_drop_15d/30d/45d/60d | 随机选真实日期区间，删除其中所有S2观测 |
| random_matched_30d/45d | 保留数量与对应block场景逐patch严格相同，随机挑选保留帧 |
| optical_missing | 所有S2不可用，SAR保留 |
| sar_missing | 升降轨SAR均不可用，S2保留 |

暂未指定物候阶段实验目的，因此没有默认季节定向删期。人工删整期观测不等同真实逐像素云遮挡，不能据此直接声称云检测或云去除能力。

## 固定时间窗与统计

统计窗口固定为`[2018-09-01,2019-12-05)`，相对参考日偏移为`[0,460)`，覆盖本数据三路日期。它是共同的日历窗口，不根据某个学生被删掉的原始日期重新确定。12个等宽区间中点为固定时间锚点。

连续缺测起点在所有能够容纳指定天数的整数日上均匀选择。区间为`[start,end)`，起点删除、终点保留。某个区间可能没有原始S2观测；保留这种结果并记录，不反复重抽去强制删帧。不能将“删30天区间”写成“删30期”或“最终最大缺口30天”。

两种gap分别记录：

- `max_internal_gap_days`：保留观测之间最大的相邻日期差；不足2次观测时为0。
- `max_gap_days`：还考虑固定窗口开始/结束边界；无观测时等于窗口宽460天。

无观测时nearest-anchor距离使用460天有限哨兵，并将`modality_present=False`。模型必须联合使用存在性，不能把0内部gap误解为密集观测。

## 可复现的随机性

计划身份包含生成器版本、实验折、patch ID、场景及其参数、seed、固定窗口/锚点；训练额外含epoch，验证/测试epoch为null。SHA256派生随机排序与区间位置，不使用Python进程相关的`hash()`，也不消耗全局随机状态。

随机保留先按独立哈希排序选定指定数量，再还原日期顺序。连续窗口起点通过SHA256拒绝取样生成，避免简单取模偏差。同一身份得到同一计划，与遍历顺序、worker调度无关。

`random_matched_30d`内部先构造完全相同的`block_drop_30d`参考计划，取它的剩余数量，再随机选同样多的帧。该对照用于区分观测数量与缺口形状的作用。

## 固定评价清单

工具已生成5折×val/test×12场景，共120份manifest、58,392条patch场景计划：

```text
outputs/missing_v1/manifests/fold_1/val/block_drop_30d_seed_1.json
outputs/missing_v1/manifests/fold_1/test/block_drop_30d_seed_1.json
...
```

每份清单包含整分区ID、完整原始日期、保留索引、实际删除数/比例、缺口统计、配置/metadata身份和清单指纹。加载时核验全部身份与分区，并重新核对日期计划。改错seed、折号、源日期或索引都会被拒绝。重新运行构建工具只核验相同已有内容，不静默覆盖不同内容。

原始数量、被删除日期等审计信息保留在manifest或`get_plan()`报告中。模型batch只接收当前剩余影像、日期、有效mask和可见统计：count、density、max gap、nearest-anchor距离和存在性。不会把保留数/原始数等推理时不可知信息送进gate。

## 数据接入与全缺失

执行顺序：原适配器读取并标准化完整样本 → MissingDataset按同一索引裁剪影像/日期/mask → collate补齐。标签不变，原始文件不变，训练标准化不重算。教师可继续从原适配器读取完整可用样本。

整模态缺失在样本中为T=0；batch所需的最小占位为一帧零值，但`length=0`、`mask=False`、`modality_present=False`。它不是一张新的有效影像。

本阶段定义了缺失数据接口；后续模型须依据存在性选择missing token/fallback，不能直接对全mask行执行普通Attention。本阶段未实现learnable token或模型前向。

## 使用方法

验证/测试必须指定固定manifest：

```python
from oatf.data import build_dataloader

loader = build_dataloader(
    root=dataset_root,
    experiment_fold=1,
    split='val',
    normalization_dir=normalization_dir,  # outputs/protocol_v1_1/normalization
    missing_scenario='block_drop_30d',
    missing_manifest=manifest_path,
)
batch = next(iter(loader))  # 当前默认batch4
```

训练使用同一场景随机位置，并在每轮创建迭代器前设置epoch：

```python
loader = build_dataloader(
    root=dataset_root, experiment_fold=1, split='train',
    normalization_dir=normalization_dir,
    missing_scenario='block_drop_30d',
)
for epoch in range(100):
    loader.dataset.set_epoch(epoch)
    for batch in loader:
        pass  # 后续训练器在此接入模型、损失与优化
```

默认`missing_scenario='none'`维持完整观测基础基线。若完整观测也需要gate统计，可显式使用`MissingDataset(base,scenario='none')`；评价亦可传none场景manifest。

## 已生成数据的实际删除效果

seed1五折测试合并共2433个patch（每patch恰测试一次）：15/30/45/60天场景分别有363/113/21/0个patch实际删0帧，平均删除约1.587/3.226/4.942/6.663帧。完整分折统计见`outputs/missing_v1/build_summary.json`。这些是删期计划统计，不是模型准确率。

## 复跑命令

```powershell
& 'E:\remote_sensing\code\utae-paps\.venv\Scripts\python.exe' -B 'E:\remote_sensing\code\oatf-net\tools\build_missing_manifests.py' --root 'E:\remote_sensing\datasets\PASTIS-R'
& 'E:\remote_sensing\code\utae-paps\.venv\Scripts\python.exe' -B 'E:\remote_sensing\code\oatf-net\tools\demo_missing.py'
```

第一条只读取metadata；第二条读取真实影像并验证12场景与默认batch4。均为CPU数据准备。迁移服务器时一起保留新工程configs、五折标准化和固定manifest；无需复制第二份原始数据。
