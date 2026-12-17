# SICKLE 水稻分割数据适配

本模块面向区域标准季节内的 Sentinel-1 与 Sentinel-2 时序。输入为两路 10 m 网格，目标是判断地块内各像素是否种植水稻。仅接入作物分割任务。

## 划分和分数的含义

[作者原论文第 7 页](https://openaccess.thecvf.com/content/WACV2024/papers/Sani_SICKLE_A_Multi-Sensor_Satellite_Imagery_Dataset_Annotated_With_Multiple_Key_WACV_2024_paper.pdf#page=7)采用按地块固定的训练、验证和测试划分，比例约为 80%、10%、10%。论文所述 2,370 个样本含测试部分，公开包的实际样本数以下载的表格为准。每种方法用一个随机种子时训练 **1 次**。如沿用论文的 0、1、2、3、4 五个种子，每个方法训练 **5 次**，各次共享同一划分。分别报告五次分数的平均值与样本标准差。

[官方发布说明](https://github.com/Depanshu-Sani/SICKLE/blob/c496cee8aadc5b6b61312f5ddb9b060f09555539/README.md#benchmarked-results)说明作者暂未公开测试集，[评估脚本](https://github.com/Depanshu-Sani/SICKLE/blob/c496cee8aadc5b6b61312f5ddb9b060f09555539/evaluate.py#L364-L380)使用验证集。仅有训练和验证时，请把表头写成 **SICKLE 验证集水稻 IoU**，同时说明是否按同一验证集早停。测试列保持空白。获得授权的独立测试真值后，方可报告测试指标。不同输入模态、类别平均方式或划分的论文分数需分别标注。

本项目用 **1 表示水稻**、0 表示非水稻、255 表示忽略。水稻 IoU 按整套评估样本的累计混淆矩阵计算，等于水稻预测与真值的交集像素数除以并集像素数。两类 IoU 的平均值另记为 mIoU。[原作者指标代码](https://github.com/Depanshu-Sani/SICKLE/blob/c496cee8aadc5b6b61312f5ddb9b060f09555539/utils/metric.py#L24-L52)将水稻放在类别 0，同时输出类级与总体指标，核对时须对齐类别顺序。

## 获取与整理数据

通过[作者仓库内的申请表](https://github.com/Depanshu-Sani/SICKLE#sickle-dataset-download)申请访问。请完整解压 CSV、两种传感器的 NPZ 和 10 m 掩膜。下面的 `<uid>` 为 CSV 中的整数 `UNIQUE_ID`。

~~~text
SICKLE/
  sickle_dataset_tabular.csv
  images/S1/npy/<uid>/*.npz
  images/S2/npy/<uid>/*.npz
  masks/10m/<uid>.tif
~~~

从包含 `sickle/` 的工程根目录执行以下命令，使用项目中的 Python、NumPy 和 PyTorch 环境。转换 GeoTIFF 另需 rasterio。训练读取准备好的缓存时无需 rasterio。

~~~bash
python -m pip install "rasterio>=1.4,<2"
RAW=/data/SICKLE
CACHE=/data/sickle-s1s2
python -m sickle.prepare --raw "$RAW" --inventory
python -m sickle.prepare --raw "$RAW" --out "$CACHE"
python -m sickle.prepare --out "$CACHE" --check
~~~

- 首次运行先核对 `csv_counts` 与 `raw_frames`。若 CSV 明列 test 行而提供的数据缺少对应真值，在前两条 `sickle.prepare` 命令末尾均加 `--public-only`。该选项只处理 train 和 val。若训练或验证缺少文件，补齐原始数据再运行。
- 使用精简示例包时在转换命令末尾加 `--toy`。若公开包只含 train/val，程序不能仅凭目录断言其与作者完整包逐一一致，请核对分发版本和下载清单。含完整测试的正式包按论文检查 2,370 行。
- 使用独立空目录保存缓存。每个样本产生一个无压缩 NPZ，另有 `manifest.json`。中途失败不会生成完成清单。若有文件损坏或更换输入，使用新的缓存目录重新准备。
- `--check` 校验每个缓存文件的 SHA-256，复核每个划分的样本数、时相数、像素数，并重新计算训练集归一化统计。训练前按相同的 `split_sha256` 和 `cache_sha256` 核对各比较方法，确保使用相同输入。

## 数据处理与泄露检查

处理逻辑参考[官方数据读取脚本](https://github.com/Depanshu-Sani/SICKLE/blob/c496cee8aadc5b6b61312f5ddb9b060f09555539/utils/dataset.py#L103-L291)及[训练配置](https://github.com/Depanshu-Sani/SICKLE/blob/c496cee8aadc5b6b61312f5ddb9b060f09555539/train.py#L648-L668)。以下为当前工程采用的统一适配规则。

1. 读取 `UNIQUE_ID`、`PLOT_ID`、`SPLIT`、`YEAR` 和 `STANDARD_SEASON`。对重复样本编号、跨划分重叠地块、缺失训练或验证划分立即报错。按 `SPLIT` 直接选择，不使用收割日期或产量筛样。
2. 10 m GeoTIFF 的第 1 波段为地块编号，第 2 波段为作物编号。仅保留当前划分地块的有效像素，避免同一图块中的相邻地块标签跨划分泄露。原始作物编号 1 映射为水稻，其他有效正编号映射为非水稻。无地块、无标注、栅格无效值和划分外像素全部忽略。
3. 以标准季节首月 1 日为第 1 天，跨年照常累计自然日，保留第 1 至 183 天。S1 日期来自文件名按下划线分隔后的第 5 段，S2 来自第 1 段或以 T 开头时的第 2 段。按日期排序，同日重复保留文件名顺序中的首个合格观测。筛除质量波段零值占比达到 25% 的帧，S1 用 VV，S2 统一用模型输入 B2 并在清单中计数。该版本的 B1 在部分图块存在粗分辨率边界零值，会将 129 个公开样本的全部 S2 时相滤掉。
4. 跟随本工程双模态方案，S1 取 VV、VH，S2 取 B2、B3、B4、B5、B6、B7、B8、B8A、B11、B12。与官方三传感器融合配置相比，本项目省去 Landsat 和两个 S2 波段。影像和标签均用最近邻对齐到 32 × 32。若有整路时序缺失、所需波段缺失、非有限输入或全忽略标签，转换会中止并标明样本编号。
5. 训练集有效时相逐波段累计像素均值和标准差。验证与测试共用训练统计。两路按批内最大时长分别补零，显式有效时相掩码取自真实序列长度。模型得到 `B,T,C,32,32` 输入，标签为 `B,32,32`。

## 无需真实数据的联测

~~~bash
python -m sickle.synthetic --out /tmp/sickle-example
python -m sickle.synthetic --out /tmp/sickle-example-test --with-test
python -m unittest -v sickle.test_sickle
~~~

第一个命令构造训练和验证两个划分，第二个另含模拟测试划分，均标记为 `synthetic`。单元测试涵盖跨年日期、同日去重、低质量帧过滤、训练统计隔离、相邻地块屏蔽、掩码补齐、划分交叠、缓存损坏等情况。

2026 年 12 月 15 日的独立版本使用公开的 1,937 个训练样本和 227 个验证样本。206 条测试记录的地块编号和掩码未公开，须选择 `--public-only`。S2 质量筛选用 B2。UTAE-SegMask 的 32 × 32 监督在有效像素中心计算 BCE 和 Dice，避免未标注邻居影响目标。RSFF 的注意力分数用 FP32。五种模型均用相同的 S1、S2、标签及划分。
