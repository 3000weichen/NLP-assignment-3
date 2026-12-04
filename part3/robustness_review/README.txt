推荐审查方式：打开 review_workspace.ipynb，选择 NLP 虚拟环境的 kernel 并运行代码格。可以逐条编辑草稿、填写标签与理由、批准或拒绝；界面不展示模型预测。只有明确点击保存才改变记录，首次保存会保留原始备份。审查 Notebook 的保存逻辑已在临时副本测试，真实数据没有被模拟批准。

鲁棒性数据审查说明（草稿，尚不能作为正式结果）

目录中准备了：
1. ood_synthetic_draft.jsonl：18条AI辅助撰写的讨论/论坛文体短段落，每类6条。它们是合成风格迁移草稿，不是自然外部OOD数据；刻意明确的立场可能使任务偏容易，不能冒充真实泛化基准。可考虑进一步引入合适的同目标外部数据，或替换不合适的合成段落。
2. paraphrase_review_template.jsonl：从当前已反复查看的dev中固定分层抽30条（每类10条、选择seed20261204）。原始文本、ID、标签已有；已补 AI 辅助改写草稿，尚未人工审核。不能在看模型错误后挑哪些改写留下。
3. minimal_pairs_draft.jsonl：8组最小对照，包含否定、作者与引用、情感与立场、宗教机构与神存在，以及无关意见。6组预期标签翻转、2组预期不变。草稿标签都需人工核查。

所有 review.status 都是 pending。AI生成和代码校验不等于人工标签审查。先审文本，后跑模型；不要根据模型是否做对来决定是否批准。

review 填写方法：
- status：approved 或 rejected。不要删除被拒绝记录，要记录拒绝理由。
- reviewer：真实审查者的代号或姓名，不由脚本自动填写。
- label：人工确认的 none/against/favor；最小对照分别填写left_label/right_label。
- note：简要解释目标立场或拒绝原因。不要只写“模型做对了”。
- 改写还需填写 paraphrased_text、method、generator_version，并确认 meaning_preserved / target_preserved / negation_preserved 为true。
- 改写若改变了真实标签，拒绝或单独记录为另一种测试，不能仍当作标签不变的paraphrase。
- 若原标签看起来有歧义，记录问题并拒绝本轮配对，不私自重写固定原文/原标签。

检查命令（NLP项目根目录，已激活虚拟环境）：
  python part3/robustness_review/validate_reviews.py
默认只检查草稿结构，并明确不代表已经审完。

人工审查完成后：
  python part3/robustness_review/validate_reviews.py --require-ready --export-ready part3/robustness_review/reviewed_set_v1.json
仍有pending、缺乏审查说明、改写为空或标签变化等情况会拒绝导出。至少保留每类3条已审OOD和改写，以及4组同时包含same/flip的最小对照。这个下限是流程检查，不是统计充分性的保证。所有记录需先决定批准或拒绝，不让脚本静默跳过待审样本。

后续统一评估：
- OOD：同一批已审数据上报告各模型accuracy/macro-F1/各类指标，同时说明来源、规模、合成限制。
- 改写：原文与改写的指标、预测一致率、原本正确变错误比例；一致可能是前后都错，不等于可靠。
- 最小对照：成对都正确比例、标签关系是否跟随预期变化，分类型报告；只看是否翻转不够，因为可能翻转后仍错。
- 前两项目基线和LLM应使用同一份冻结数据，避免各自挑样本。

当前没有新增GPU鲁棒性结果，也没有人工批准记录。不要把本目录当成已完成project问题4。
