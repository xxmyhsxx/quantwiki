---
name: use-quant-wiki
description: "使用量化 Wiki 回答问题、研究方案、分析推理性能或开发 GPU 算子；用户指定 Wiki 专家时，支持任务内委派或独立聊天咨询。用户明确要求向项目接入、安装或外派时，安装完整能力包并核验。"
---

# 使用量化 Wiki

## 任务

根据任务选择包内能力，完成后统一回传反馈。

## 输入

当前任务或咨询问题、目标约束及相关材料位置。应用代码、环境和运行记录属于应用项目；独立咨询没有应用项目时使用当前任务目录。知识库、源包、反馈目录以 `package.json` 的绝对绑定为准，不能从应用目录猜测。当前 Wiki 为 `/Users/xiao/Documents/Projects/quantwiki`。

## 原则

准备、安装、发布和反馈的核验由工具完成。成功后不再追加 `status`、`verify`、目录扫描或清单比对；只有失败或结果矛盾时定向排查并报告阻塞。

## 工作步骤

### 1. 准备本次版本

同任务已有快照时继续使用。新任务将入口所在目录设为 `quantwiki_package`，在应用任务目录中选一个尚不存在的快照绝对路径，设为 `quantwiki_snapshot`：

```sh
python3 -B "$quantwiki_package/scripts/package.py" prepare --output "$quantwiki_snapshot"
```

有更新授权才加 `--allow-update`。工具核验完整包、执行已授权的干净镜像更新并建立快照；已有定制和冲突受保护，更新保留旧包。源端不可达、未发布或未获更新授权时，按返回结果使用有效本地版本并说明限制。

成功后使用返回的 `snapshot` 路径，记录版本、内容标识和限制，读取快照入口。执行期间不切换版本；内部规范及辅助材料都从该快照读取。

### 2. 使用所需能力

按问题读取下列规范，路径相对于任务快照，不默认加载全部：

| 当前需要 | 内部规范 |
| --- | --- |
| 定位、解释、比较或分析已有知识 | [wiki-query](skills/wiki-query/SKILL.md) |
| 查证、推导、研究或验证方案 | [wiki-research](skills/wiki-research/SKILL.md) |
| 制定推理性能测试、分析测量或定位系统与算子瓶颈 | [wiki-performance-analysis](skills/wiki-performance-analysis/SKILL.md) |
| 实现或优化 CUDA/Triton 算子 | [wiki-kernel-writing](skills/wiki-kernel-writing/SKILL.md) |

知识读取交给 query，不预读整份 INDEX、SELF、READING 或 LOG。查询不读 raw；研究核验来源时明确范围和版本。

指标概念查询使用 query；系统性性能诊断使用 performance-analysis，复用已有基线和原始记录。确定需要算子实现且已有授权后，携带假设与验收条件转入 kernel-writing；仅询问测试方案不自动运行实验。

公共知识和共享方法的修订交维护端，不调用未下发的维护 Skill。算子知识在迭代前准备，执行中不追加外部 Wiki 查询；用户指定专家咨询时按下节暂停处理。

### 咨询 Wiki 专家：用户指定时

读取快照内的[专家角色](agents/wiki-expert.md)，按使用场景处理，不自动触发咨询：

- **任务内委派：**通过可用的 sub-agent 工具无上下文启动专家，传入角色文件及快照的绝对路径、用户相关原话与已确认目标、当前现象和证据位置，以及主 Agent 的判断和已有尝试。材料缺失如实注明，不要求填满交接表。同一问题有新证据时可续接原专家；无法启动时说明限制，不声称已完成独立咨询。
- **独立聊天：**当前 Agent 直接按角色说明与用户讨论，无需再启动 sub-agent。不默认拥有其他聊天上下文，也不自行创建聊天或向其他聊天发送建议。

若正在算子迭代，主 Agent 保留当前版本和有效结果，在下一次改动前暂停。专家只读分析，主 Agent 收到建议后执行已授权的检查或改动；重要设计或范围变化仍先与用户讨论。专家模型遵循当前配置或用户指定。

### 3. 回传反馈并交付

任务结束时读取快照内的[反馈模板](references/feedback-template.md)，整合内部能力及专家的材料，在应用已有记录位置（独立咨询则为当前任务目录）保存一份 UTF-8 Markdown。专家受委派时不另回传；独立聊天由当前 Agent 回传，使用能力填写实际采用的 query 或 research。按模板记录用户需求与关键讨论、实际查询与结果、对用户的帮助和后续深化建议；普通查询可简写，不为填满栏目补造需求或建议。

帮助指数及评价依据按模板填写。实验结论保留相关版本、配置和证据位置，不复制完整业务代码或对话。将 Markdown 绝对路径设为 `quantwiki_feedback_input`，执行：

```sh
python3 -B "$quantwiki_snapshot/scripts/package.py" feedback --input "$quantwiki_feedback_input"
```

工具检查结构与评分格式，补入日期和包版本，按“日期-主题.md”新增可读记录；同名加数字后缀，不覆盖已有记录。只提交一次，续接复用已回传位置；工具不会按内容去重。失败时交付反馈文本并说明未回传，不换目录写入。反馈不会自动修改 Wiki 或源 Skill。

### 接入：明确要求时安装

读取接收方协作约定，确认可访问的接收项目绝对路径，设为 `quantwiki_project`，将 `quantwiki_package` 设为实际包目录：

```sh
python3 -B "$quantwiki_package/scripts/package.py" install --project "$quantwiki_project"
```

共享接入改用 `install --skills-dir`，传入已确认的 Skill 目录，二选一；不猜全局路径。仓库 URL 或服务器地址尚未对应接收目录时，说明缺少的路径或连接信息。

工具创建目录并安装完整包，项目位置为 `.agents/skills/use-quant-wiki/`，共享位置为 `<Skill目录>/use-quant-wiki/`。相同内容可复用；有更新授权才加 `--allow-update`，保留旧包备份。来源冲突、定制或接收位置不明时保留并报告，不接管、不初始化项目 Git 或改写项目说明。

依据返回结果交付位置、版本、安装记录和备份；知识访问另按目标环境确认。纯安装至此结束，不生成使用反馈；同时有应用任务时，从返回的安装路径准备任务。

### 维护：发布源包

维护者按 skill-creator 同步设计与执行，检查全部能力、依赖和引用。将 `quantwiki_package` 设为绑定源包，`quantwiki_version` 设为大于当前版本的正整数：

```sh
python3 -B "$quantwiki_package/scripts/package.py" publish --version "$quantwiki_version"
```

首次发布或调整能力清单时使用 `--metadata` 提供含 `schema_version: 1`、名称、绑定和能力的 JSON；其余发布沿用清单。保留全部已确认能力与实际绑定，包内文件变化才升级包。使用端不能发布未知草稿。按 Wiki 约定记录结果；发布不自动安装或推送 Git。

## 输出

先回答问题或给出成果，再补关键依据、条件与限制。使用自然、具体的语言，解释必要术语；删去重复结论、空泛评价和不影响用户判断的内部流程。所用版本与能力简记，详细反馈和实验记录提供位置；算子结果按内部规范交付。

## 校验

核对答案与实际结果、版本和路径一致，区分安装成功、知识可访问和应用实测。发出前删掉不影响理解、判断或行动的句子。
