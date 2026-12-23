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

### 何时停止搜索

每个里程碑有三种状态，分别为完成（`achieved`）、部分完成（`partial`）和未完成（`missed`）。搜索程序按以下优先级比较每次回放与原始基线。

1. 最终任务是否由失败转为成功。
2. 已完成里程碑的最大编号是否增加。这里允许中间存在未完成项。
3. 最大编号不变时，紧接其后的目标是否从未完成变成部分完成。
4. 已完成的里程碑总数是否增加。

一旦出现进展，程序即停止搜索。第 2 或第 3 项出现退步时，本次尝试判为无进展，后续指标不能抵消该退步。若所有尝试均无进展，搜索在候选方案用尽或达到尝试上限时结束。

## 实验记录

自动修复搜索覆盖 8 个初始失败场景，共执行 13 次回放。下表按每个场景最后一次回放的复评结果分类。

| 最终结果 | 场景编号 | 场景数 | 回放次数 |
| --- | --- | ---: | ---: |
| 最终答案匹配 | 5、12、33 | 3 | 4 |
| 仅有阶段性进展 | 24、42 | 2 | 3 |
| 未达到进展条件 | 11、34、37 | 3 | 6 |

**场景 12** 要求计算两个电影票房前十榜单中重合的影片数量。原轨迹已取得两份榜单，但在比较时漏掉一部影片。修复第 11 步后，最终答案从 5 改为 6，完成的里程碑从 3 项增至 4 项。

**场景 42** 要求按字母顺序选出第五项。原指令直接选择页面第五个标签。改为先排序再选择后，完成的里程碑从 1 项增至 4 项，最终答案仍未通过。

### 统计口径与局限

- 搜索停止原因与最终作答分别记录。场景 5 的历史停止原因为 `completed_count_increased`，最终复评的 `is_successful` 为真，因此计入答案匹配。按当前规则重新计算时，`reason_changes` 会列出这处差异。
- 历史修复请求包含参考答案，存在信息泄漏风险。当前版本移除了修复请求中的直接答案字段，但归因模型仍可接触参考答案，候选摘要也可能带入相关线索。
- 当前版本在评分前检查替代消息是否出现在新会话中。表中数据来自历史运行，尚未用更新后的代码重新完成在线实验。
- 本组探索性实验没有设置同一检查点下保留原指令的重复运行对照。观察到的变化可能受模型采样和外部检索影响，无法据此确认唯一根因或估计一般任务的修复率。

## 离线复核

在仓库根目录使用 Python 3.11 运行以下命令。离线复核只需要标准库。

```sh
python audit_results.py
python -m unittest discover -s tests -v
```

[复核脚本](audit_results.py) 读取[脱敏评估记录](examples/results.json)，调用搜索主程序的比较函数，输出场景数、尝试次数、结果分类和停止原因差异。此过程不调用模型，也不重新执行智能体。

## 运行检查点回放

### 安装环境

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

### 准备输入

在 `ACV/misc/DoVer` 下准备以下文件。原始日志、检查点、浏览器资料及第三方数据集不随本仓库分发。

| 输入文件 | 用途 |
| --- | --- |
| `Agents_Failure_Attribution/Who&When/Hand-Crafted/{编号}.json` | [Who&When](https://github.com/mingyin1/Agents_Failure_Attribution) 任务描述与参考答案 |
| `GT/scenario{编号}_steps.txt` | 人工参考步骤 |
| `*_history.json` | 供归因和进度评估读取的消息历史 |
| `*_history.pickle` 和 `*_cache.pickle` | 同一次运行保存的历史对象与状态缓存 |

仅加载自己生成或已验证来源的 pickle 文件。通过环境变量设置 `OPENAI_API_KEY`，按需配置 `OPENAI_BASE_URL` 和 `M1_MODEL`。在线回放会调用模型和外部工具，可能产生费用，请使用隔离环境。

### 启动搜索

```sh
python scripts/run_local_repair_search.py --scenario 12 --round 1 \
  --hist-path logs/scenario_12/1/scenario_12_history.json \
  --history-pickle logs/scenario_12/1/scenario_12_history.pickle \
  --cache-pickle logs/scenario_12/1/scenario_12_cache.pickle \
  --human-annotation-steps-file GT/scenario12_steps.txt \
  --search-name search_01
```

每次运行使用新的 `--search-name`，避免覆盖已有结果。上述命令将搜索汇总写入 `logs/scenario_12/1/search_01/search_summary.json`。各候选目录保存修复方案、回放轨迹和复评结果。

## 许可

项目沿用上游 [MIT 许可](LICENSE)，保留 Microsoft 版权声明。第三方数据集适用各自的使用条款。
