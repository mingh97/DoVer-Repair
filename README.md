# DoVer-Repair

面向多智能体协作的错误检测技术研究。基于 [Microsoft ACV 中的 DoVer](https://github.com/microsoft/ACV/tree/cc92001c9e6159a2b96464abeb9a66654d4d304b/misc/DoVer)，用候选步骤搜索、单步消息替换和检查点回放，观察一次局部干预如何改变后续执行。

## 离线核对实验结果

在本仓库根目录使用 Python 3.11 运行以下命令，无需密钥或网络。

```sh
python audit_results.py
python -m unittest discover -s tests -v
```

[逐次评估记录](examples/results.json) 只保留场景与步骤编号、修复序号、子目标状态、复评成功标记和历史停止原因。离线程序调用 [搜索脚本](scripts/run_local_repair_search.py) 的实际比较函数，检查停止原因与复评结果。它不会调用模型或重新执行智能体。

| 按最终复评分类 | 场景编号 | 场景数 |
| --- | --- | ---: |
| 最终答案匹配 | 5、12、33 | 3 |
| 只有阶段性进展 | 24、42 | 2 |
| 未达到进展条件 | 11、34、37 | 3 |

8 个原始失败场景共回放 13 次。第 5 号场景在历史汇总中记为 completed_count_increased，但逐次复评中的 is_successful 为真。当前规则优先判定任务成功，因此报告一处 reason_changes。第 1 号场景来自独立的 trial 流程，不纳入本组。所有记录来自探索性实验，未设置同检查点无干预重跑对照。答案匹配不保证过程可靠，更不能证明唯一或最早的根因。

## 代码与运行流程

1. [基线评估](scripts/run_milestone_pipeline.py) 根据人工参考步骤抽取里程碑。每项分为完成、部分完成和未完成。回放后复用同一份里程碑文件。
2. [根因候选](scripts/root_cause2.py) 先召回再排序。[局部修复](scripts/local_repair_generator.py) 保留原步骤的角色，使用截至该步的历史片段生成替代消息。
3. [回放控制](scripts/manual_local_repair.py) 调用 [状态加载器](scripts/state_loader.py) 加载可信历史与缓存。按时间戳定位消息，调用 AGDebugger 的 editAndRevertHistoryMessage，重启消息循环，保存新分支和事件。
4. [自动搜索](scripts/run_local_repair_search.py) 依次比较任务成功、已完成项最大编号、紧接该编号的下一项状态、完成总数。若前一优先项退步，较低优先项的增加不能抵消。首次取得进展即停止，否则换修复方案或候选，直至耗尽。最大编号不要求此前所有里程碑均完成。

### 公开版本与历史实验的差异

历史版本会把参考答案传入修复生成请求，即使提示词限制了可使用的信息，仍存在泄漏风险。公开版已移除修复请求中直接传入的参考答案和本机文件路径。归因模型仍能看到参考答案，候选摘要可能携带线索，尚未实现完全隔离。新版本还在保存后核对当前会话中是否确实出现替代内容，找不到则中止评分。上述改动没有重新运行付费实验，表中仍为原始记录。

## 在 DoVer 环境中运行真实回放

这是上游工程的覆盖包。请另建干净工作目录，保留自己的原始日志与检查点备份。Python 3.11、Node.js 18+、浏览器与模型接口是运行时依赖。以下示例在 Bash 中执行。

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

按上游说明准备兼容的 Magentic-One 环境。把 [Who&When](https://github.com/mingyin1/Agents_Failure_Attribution) 对应任务放在 Agents_Failure_Attribution/Who&When/Hand-Crafted/{编号}.json。自行准备对应的人工参考步骤、同一次运行的历史 JSON、历史对象和状态缓存。只加载自己生成或已验证来源的 pickle。将 OPENAI_API_KEY 保存在运行环境中，按需配置 OPENAI_BASE_URL 和 M1_MODEL。真实执行可能产生模型费用和外部工具调用，请使用隔离环境和无敏感内容的任务。

```sh
python scripts/run_local_repair_search.py --scenario 12 --round 1 \
  --hist-path logs/scenario_12/1/scenario_12_history.json \
  --history-pickle logs/scenario_12/1/scenario_12_history.pickle \
  --cache-pickle logs/scenario_12/1/scenario_12_cache.pickle \
  --human-annotation-steps-file GT/scenario12_steps.txt \
  --search-name repair_demo_01
```

每次运行请使用新的搜索名称。结果在 logs/scenario_12/1/repair_demo_01/search_summary.json。仓库不包含原始会话、参考答案、缓存、浏览器资料或数据集。已验证离线统计与脚本入口，完整在线执行依赖用户的模型与检查点版本。

## 来源和许可

上游 DoVer 提供 AGDebugger、Magentic-One 接入、原有干预流程及部分工具函数。本仓库保留上游 MIT 许可和 Microsoft 版权声明，包含本地修改的 app.py、backend.py、脚本和提示模板。研究扩展主要包括候选筛选、局部修复搜索、固定里程碑复评与结果审计。数据集遵循各自的使用条款。
