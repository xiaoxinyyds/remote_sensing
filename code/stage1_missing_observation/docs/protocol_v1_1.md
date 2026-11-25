# 统一实验协议 v1.1：默认batch4

日期：2026-11-08。依据用户明确要求，将新实验默认batch size设为4。机器配置为[protocol_v1_1.json](../configs/protocol_v1_1.json)，`Protocol.from_file()`当前默认读取此文件。

相对[归档的v1机器配置](../configs/protocol_v1.json)，仅`protocol_id`改为`oatf_pastis_r_v1_1`、`training.batch_size`从2改为4。五折划分、标签、全日期、标准化、100epoch、Adam lr0.001、统一AMP和评价规则均不变。旧v1机器配置及其输出保留为历史记录；[完整协议说明](protocol_v1.md)现已同步当前batch4约定。

当前协议指纹：`942959aa373d51347f271e63a85176e02cd4cc0771e0851d693f0a184679ed5e`。

新数据制品位于`outputs/protocol_v1_1`。五折标准化数值与v1逐项相同，因为batch大小不影响原始训练数据的均值/方差；新文件的`derived_from`记录旧统计来源与SHA256。适配器仍核验新协议指纹、训练ID和metadata。没有因改batch重复扫描或重新估计不同的统计。

老师的方法论没有强制batch2。本机官方U-TAE训练入口的默认值为4，本项目先前复现也使用4。三路完整时序网络的训练激活与单S2不同，32G是否足够须在模型完成后用真实batch4执行前向、反向和AMP峰值测量；当前已验证的是CPU数据batch4。

缺测规则另由[missing_v1.json](../configs/missing_v1.json)固定，并绑定本协议指纹。缺测增强仍是独立实验因素，基础S2-only与Late Fusion默认使用完整可用观测，不会因生成缺测工具而自动启用增强。

原文补充核查：第一篇多模态论文§4.2规定语义分割batch4，§4.4明确说明约200期观测的Late Fusion在32GB显存上无法容纳batch4，需要temporal dropout缩短序列。来源：https://arxiv.org/html/2112.07558 。因此batch4是本阶段保留的默认目标，AMP及后续显存实测不能省略；不会为了适配显存而静默改变缺测增强对照。
