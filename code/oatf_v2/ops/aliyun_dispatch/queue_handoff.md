# 阿里云 A10 分流与原队列交接

两台 AutoDL 沿用共享目录下的 queue_plan.json、原条目顺序和模型首折放行标记。仅在已确认归属阿里云的原服务器上替换调度程序。当前训练进程继续使用原命令、环境和日志。

## 分流记录

共享目录下的 aliyun_dispatch.json 是按模型和折标识到机器的映射。例如

~~~json
{
  "utae_segmask-f3": "aliyun_a10",
  "utae_segmask-f5": "aliyun_a10"
}
~~~

- 用同目录临时文件原子替换归属记录。启动新版队列前必须已存在合法记录，空映射代表无分流任务。
- 归属只覆盖原队列中未启动的折。已经有本地结果、当前正在训练或有本地运行目录的折不能转派。
- 原队列仍保留转派条目。阿里云正式结果到达前，状态为 delegated，后面的可运行项继续按原顺序执行。
- 从归属记录撤回一项前，先确认阿里云侧没有训练、没有评估，也不会再启动该任务。撤下未启动项后，原队列将从 delegated 恢复为 queued。归属无超时回收机制。
- 原队列必须已经在实时状态中确认指定折以 delegated 显示，且没有 dispatch_conflict 或 dispatch_error，阿里云才可启动该折。归属记录与已确认的阿里云排程需一致。

## 切换 supervisor

把 queue_aliyun.py 和 rollout_aliyun_queue.py 放至原服务器既有训练根目录，保留原 queue_earlystop.py。用同一项目解释器执行

~~~sh
"$PY" -B "$ROOT/rollout_aliyun_queue.py" \
  --root "$ROOT" --shared "$SHARED" --host west_b --data-root "$DATA"
~~~

涉及西部 E 时将参数换成 west_e。脚本核验原调度程序、进程参数和训练子进程身份，暂时冻结调度器，确认继任者已就绪并等待同一把队列锁后才结束旧调度器。确切的训练子进程在原位置运行，继任调度器接管进度报告并等待其正式结果。该过程不向训练进程发信号。

实时状态见原根目录的 queue_state.json 和共享镜像。切换完成的身份回执位于 .queue_aliyun_rollout.json。若后续需要重启新版调度进程，使用相同参数直接执行 queue_aliyun.py，程序会自动识别尚在运行的已接管训练。启动前仍要核对此时只有一个 supervisor。若在 rollout 中断后看到已验证的旧 supervisor 仍停留在状态 T，需先核对正在运行的 successor、进程身份与队列锁，再决定恢复旧 supervisor 或启动 successor。

## 回执与交付

共享目录中的 aliyun_a10_receipts/<job_id>.json 仅接收已完成的正式测试回执。回执中至少包括 model、experiment_fold、formal_result=true 和 scenarios.none.complete_coverage=true。也可加入 id。有效回执将原队列对应折更新为 complete；缺失及覆盖不完整的回执让该折保持 delegated。真实训练结果、最佳权重和历史仍由阿里云运行目录提供。

本地验证用 WSL Ubuntu 执行 python3 -B -m unittest -v test_aliyun_queue。测试覆盖跳过多个外部分配、正式回执判定、删除未开始的转派记录、训练中的状态镜像以及旧调度器交接时模拟训练子进程不被中断。


