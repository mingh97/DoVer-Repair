# DoVer-Repair

**面向多智能体协作的错误检测技术研究**

当多个智能体协作失败时，修改哪一条消息可能改变任务结果？DoVer-Repair 从失败轨迹中筛选可疑步骤，针对单条消息生成修复方案，再从对应检查点恢复执行。通过比较原轨迹与回放轨迹，研究者可以检查哪些子目标得到改善，以及最终答案是否正确。

本项目基于 [Microsoft ACV 的 DoVer](https://github.com/microsoft/ACV/tree/cc92001c9e6159a2b96464abeb9a66654d4d304b/misc/DoVer)，沿用 AGDebugger 的状态恢复机制和 Magentic-One 团队，扩展了候选步骤筛选、局部修复搜索和固定里程碑复评。

## 工作流程

| 阶段 | 处理方式 | 实现 |
| --- | --- | --- |
| 建立基线 | 从人工参考步骤中提取里程碑，根据原始日志逐项判断完成程度 | [里程碑评估](scripts/run_milestone_pipeline.py) |
| 定位候选步骤 | 先列出可能导致失败的步骤，再根据发生时间、日志证据和可修复性排序 | [两阶段归因](scripts/root_cause2.py) |
| 生成局部修复 | 保留原消息的分工，结合候选原因和截至该步的历史生成替代消息 | [修复生成器](scripts/local_repair_generator.py) |
| 执行回放 | 加载历史与状态缓存，按时间戳定位消息，替换内容后启动新的执行分支 | [状态加载](scripts/state_loader.py) · [回放控制](scripts/manual_local_repair.py) |
| 评估与搜索 | 复用基线里程碑评估新轨迹。若没有进展，继续尝试其他修复或候选步骤 | [搜索主程序](scripts/run_local_repair_search.py) |

## 如何选择修复步骤

候选定位分两轮进行。第一轮从完整轨迹中找出有日志证据支持的可疑步骤。第二轮比较各个候选，优先选择较早出现、影响后续执行且能通过局部修改处理的步骤。每个候选都关联原始消息的时间戳，供回放时定位。

## 如何回放与复评

系统保留目标步骤之前的上下文，替换该步消息并截断旧轨迹的后续部分。AGDebugger 从检查点恢复智能体状态，Magentic-One 继续执行任务。新分支中的消息可能获得新的时间戳，因此系统还会在当前会话中核对替代消息的内容。

回放前后使用同一组里程碑。评估器根据执行证据判断各个子目标的完成程度，允许智能体通过不同路径完成同一目标。最终答案和中间进度分别记录。

### 何时停止搜索

每个里程碑有三种状态，分别为完成（`achieved`）、部分完成（`partial`）和未完成（`missed`）。搜索程序按以下优先级比较每次回放与原始基线。

1. 最终任务是否由失败转为成功。
2. 已完成里程碑的最大编号是否增加。这里允许中间存在未完成项。
3. 最大编号不变时，紧接其后的目标是否从未完成变成部分完成。
4. 已完成的里程碑总数是否增加。

一旦出现进展，程序即停止搜索。第 2 或第 3 项出现退步时，本次尝试判为无进展，后续指标不能抵消该退步。若所有尝试均无进展，搜索在候选方案用尽或达到尝试上限时结束。

## 使用指南

### 离线复核

在本仓库根目录使用 Python 3.11 执行以下命令。复核脚本使用标准库读取 `examples/results.json` 并重新计算已有记录的结果，无需配置模型密钥。

```sh
python audit_results.py
python -m unittest discover -s tests -v
```

### 从检查点运行修复搜索


#### 安装环境

本仓库提供对上游 DoVer 的修改文件。建议在独立的 Python 3.11 环境中安装，准备 Node.js 18+ 和浏览器运行环境。以下 Bash 命令从新的工作目录执行。

```sh
git clone https://github.com/microsoft/ACV.git
git -C ACV checkout cc92001c9e6159a2b96464abeb9a66654d4d304b
git clone https://github.com/mingh97/DoVer-Repair.git
cp -R DoVer-Repair/scripts DoVer-Repair/analysis DoVer-Repair/src ACV/misc/DoVer/
cd ACV/misc/DoVer
python -m pip install -r requirements.txt
(cd src/agdebugger/frontend && npm install && npm run build)
python -m pip install -e src/agdebugger -e src/autogen-agentchat -e src/autogen-ext
python -m playwright install chromium
python scripts/run_local_repair_search.py --help
```

#### 准备数据集与人工参考步骤

在 `ACV/misc/DoVer` 下获取 [Who&When 上游仓库](https://github.com/mingyin1/Agents_Failure_Attribution)。

```sh
git clone https://github.com/mingyin1/Agents_Failure_Attribution.git
mkdir -p GT
```

确认所选场景位于 `Agents_Failure_Attribution/Who&When/Hand-Crafted/{编号}.json`。里程碑提取还需要该任务的人工参考步骤。若已有标注，将它保存到 `GT/scenario{编号}_steps.txt`。也可以根据任务编写参考步骤，每行写一个预期动作及其结果。

在运行环境中设置 `OPENAI_API_KEY`，按需设置 `OPENAI_BASE_URL`。在线运行会调用模型和外部工具，可能产生费用。

#### 生成基线日志和检查点

安装步骤保留了 ACV 上游的 `scripts/simulation_runner.py`。它读取数据集中的任务，启动 Magentic-One，并在任务结束时保存基线日志和两个检查点文件。以下命令使用场景 12，指定第 1 轮。

```sh
python scripts/simulation_runner.py --scenario 12 --round 1 --task-source question --model gpt-4o --auto-exit
```

检查 `logs/scenario_12/1/` 中的 `scenario_12_history.json`、`scenario_12_history.pickle` 和 `scenario_12_cache.pickle` 是否齐全。同一次运行生成的三个文件一起传给搜索脚本。修复搜索以失败轨迹为起点。如果这轮已经答对，可换一个场景，或用新的轮次生成基线并同步修改搜索命令中的轮次和路径。

#### 启动搜索

```sh
python scripts/run_local_repair_search.py --scenario 12 --round 1 \
  --hist-path logs/scenario_12/1/scenario_12_history.json \
  --history-pickle logs/scenario_12/1/scenario_12_history.pickle \
  --cache-pickle logs/scenario_12/1/scenario_12_cache.pickle \
  --human-annotation-steps-file GT/scenario12_steps.txt \
  --search-name local_repair_01
```

每次运行使用新的 `--search-name`，避免覆盖已有结果。上述命令将搜索汇总写入 `logs/scenario_12/1/local_repair_01/search_summary.json`。各候选目录保存修复方案、回放轨迹和复评结果。

## 许可

项目沿用上游 [MIT 许可](LICENSE)，保留 Microsoft 版权声明。第三方数据集适用各自的使用条款。
