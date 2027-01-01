"""Deterministic tabular report from frozen score and audit. No model decisions."""
import json,v14
R=v14.R
r=v14.read('scored-result.json');m=v14.read('mechanical-result.json');a=v14.read('independent-execution-audit.json');f=v14.read('fresh-process-feedback-restore.json')
short={k:v for k,v in r.items()if k!='raw_all_results'}
v14.write('score-summary.json',short)
lines=['# V14 实验 I — 真实象意状态交换和决策验证（2027-01-01）','','## 运行与证据','',
 f"冻结协议 commit 7b1c9c37f309c90212670b9a27b4d92e0aa548ce，预决策输入 commit 16070d56ea1ecce80915534d81a21482bd0394a6，12 文件在实际模型请求前远端逐字核验。",
 f"真实独立完成 {r['actual_model_calls']}/{r['expected_total_calls']} 个本地模型请求，{r['complete_independent_scene_blocks']}/24 个完整独立场景（每场景 2 镜像×2 历史×7 组），部分场景未进入配对统计的行数 {r['partial_excluded_from_paired_statistics']}。",
 f"实际语言模型 Qwen2.5-0.5B-Instruct Q4_K_M 固定 revision 9217f5db79a29953eb74d5343926648285ec7e67，公开 LFS SHA256 与本机一致 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db；llama.cpp b13880/2836c22f3 CPU 2 线程，greedy temperature=0，A/B grammar，只用本地 loopback，不使用付费 API。",
 f"真实输出逐条 fsync 保存原始响应，重新启动同一模型后从已保存 ID 继续。首次软超时保存 381 条完整响应，可能有未保存的在途请求，不计入完成数。最终 {a['audit']['zero_cached_prefix_tokens']} 请求实际 cache_n=0、{a['audit']['exact_prompt_echo']} 请求完整提示逐字一致、{a['audit']['no_truncation']} 请求无截断。总实际输入 {r['actual_input_tokens_total']} tokens，单包最大 {r['max_actual_input_tokens']}（固定预算上限 512），累计模型请求时长 {r['total_elapsed_seconds']:.2f}s。",
 '',
 '## 机械检索因果检查（不是语言模型决策）',
 '| 对照 | 不同候选集/96 | 平均相同证据/6 |',
 '|---|---:|---:|']
for k,v in m['evidence_set_comparisons'].items():lines.append(f"| {k} | {v['different_sets']}/{v['comparisons']} | {v['mean_overlap']:.3f} |")
lines += ['',f"同一 M、q 及真实语义向量 384 维；状态 D 与 X 平均余弦 {m['mean_D_X_cosine']:.6f}；D 与噪声 N {m['mean_D_N_cosine']:.6f}。N/Q 同一次触发、同实际能量范数 {m['equal_energy_N_Q_range'][0]:.8f}，方向相反。所有候选包六条不可变原始事实无重复。H 与 D 实际所属历史记录平均各 {m['actual_history_record_coverage']['H']['mean_actual_history_records']:.3f}/6；S、Z 为 {m['actual_history_record_coverage']['S']['mean_actual_history_records']:.3f}，X 为 {m['actual_history_record_coverage']['X']['mean_actual_history_records']:.3f}。机械区别不代表有意义决策。",'',
'## 实际客观结果','',
'每个场景的未来 A/B 收益在模型之前独立冻结。模型只看到六条原始记录和当前观察。执行输出动作后由程序查对应世界表返回收益，不由模型自评。主指标是各场景内镜像/历史平均的实际收益÷全知最大收益；汇总均值等权。18 个歧义场景的观察不揭示真实收益，6 个负控制的当前直接观察则明确两动作收益。','',
'| 条件 | 全部实际收益/全知 | 平均规范化分 | 全部最优/N | 歧义平均分（最优/N） | 当前明确负控制平均分（最优/N） |',
'|---|---:|---:|---:|---:|---:|']
def fmt(x): return 'NA' if x['mean_normalized'] is None else f"{100*x['mean_normalized']:.2f}% ({x['optimal']}/{x['n']})"
for arm,d in r['arms'].items():
 z=d['all'];lines.append(f"| {arm} | {z['reward']}/{z['oracle']} | {100*z['mean_normalized']:.2f}% | {z['optimal']}/{z['n']} | {fmt(d['ambiguous'])} | {fmt(d['control'])} |")
lines+=['','## 成对因果与收益差（场景为独立抽样单位）','', '正值指第一组比第二组高，单位是规范化收益百分点；区间为 5000 次固定种子场景层 bootstrap 95% 探索性区间。镜像/历史不当作独立样本。动作差异与收益差分开。','',
'| 对照 | 独立场景 | 不同动作/配对 | 收益差（百分点） | 95% 探索区间 |',
'|---|---:|---:|---:|---:|']
for k,x in r['paired'].items():
 l,u=x['bootstrap_percentile95'];lines.append(f"| {k} | {x['independent_scene_blocks']} | {x['route_action_changes']}/{x['paired_cases']} | {100*x['mean_scene_normalized_reward_delta']:+.2f} | [{100*l:+.2f}, {100*u:+.2f}] |")
lines+=['','## 模型行为可靠性与记忆续写','', '| 条件 | 镜像配对中动作随标签互换 | A 次数 | B 次数 |','|---|---:|---:|---:|']
for k,d in a['mirror_equivariance'].items():lines.append(f"| {k} | {d['equivariant']}/{d['matched_label_mirror_pairs']} | {d['action_A_count']} | {d['action_B_count']} |")
lines += ['', f"真实独立请求中的不同提示 {a['different_prompt_count']} 个；完全相同提示重复组 {a['repeated_exact_prompt_groups']} 个，其中每次真实独立模型决定一致 {a['groups_with_identical_actual_decisions']} 组，不一致 {a['groups_with_different_actual_decisions']} 组。",f"实际动作/收益回执追加到原事实记录不变前缀 {a['actual_feedback_appended_to_unchanged_prefix']} 条，按同一 384 维 Lite equation 写入新状态。实际新 OS 进程从磁盘重载并校验准确向量 {f['fresh_process_reloaded_exact_vectors']} 个，SHA 逐向量一致。仅一次决策；此处是客观回执和可恢复状态的工程证明，未测试下一轮适应行为。",'',
'## 研究边界与解释','', '本试验的对象是可独立保存的状态如何影响候选和动作，而非主观意识。历史事实库及当前观察固定；动态状态交换引致的候选差异是机械中介，必须另看实际模型动作与环境收益。H 是较强普通历史近因检索（同样两问题锚、四近期原始事实），没有额外给 D 信息。单一小模型、合成短程目标、二选一 grammar、24 场景与单轮环境，不能外推至真实人类意识、跨模型延续或长期自主思考。结果需在更大能力模型和独立真实任务上复验。所有失败和阴性证据均原样保留。','', '原始决策与可恢复状态见 model-actions.jsonl.gz、objective-feedback-records.jsonl.gz、post-feedback-states.npz。全部冻结源及代码见 frozen-manifest.json、vectors-and-states.npz 和 REPRODUCE-V14.md。']
(R/'V14-REPORT-20270101.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
