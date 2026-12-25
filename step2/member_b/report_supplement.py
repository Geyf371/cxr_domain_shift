"""Append the B sensitivity checks and frozen-model control to the printable report."""
import json
from pathlib import Path

HOME=Path(__file__).resolve().parent
OUT=HOME/'deliverables'
S=HOME/'results/supplement'
def js(path):return json.loads(path.read_text())
def f(x):return f'{x:.4f}'
def method(x):return '单模板' if x['method']=='pretrained' else '五模板'


def append(r,small,DOMAIN,SHORT):
    summary=js(S/'summary.json')
    drift=js(S/'drift/summary.json')
    replay=js(HOME/'private/val_work/outputs/replay_audit.json')
    verify=js(S/'verification.json')
    r.start('目标域的 AUC 增益有多稳定？','以 CheXpert 的 762 位有效患者为抽样单位。每次有放回抽取 762 人，两种模板和五类标签共用同一组索引。')
    r.image(S/'bootstrap_intervals.png',230)
    r.text('五类 Macro AUC 的差值为 +0.0627，95% 区间为 [-0.0141, +0.1332]。区间包含 0，当前样本不足以确认五模板有稳定优势。两种方法在目标域的宏 AUC 都低于 0.5。')
    r.text('种子固定为 42，重采样 1,000 次。若所报范围内有病种缺少阳性或阴性，该次无效，不补抽。五类比较保留 929 次，另 71 次均因肺不张缺少阴性被排除。区间取有效差值分布的 2.5% 和 97.5% 分位点。',small)
    r.heading('肺不张只有 3 个有效阴性，单独检查其影响')
    r.text('肺不张的 AUC 差值为 +0.2774，贡献五类宏差值中的 +0.0555。排除后，共同四类差值仅 +0.0090，全部 1,000 次有效。肺实变和肺水肿方向相反。逐病种区间未经多重比较校正，仅用于探索。',small)
    r.image(S/'disease_profiles.png',189)
    r.text('圆点代表单模板，三角形代表五模板。阳性率按各病种有效标签计算，两种模板共用同一分母。',small)

    r.start('验证集阈值为何让 F1 升高？','补充实验按说明书第 2 步执行。只使用 MIMIC 验证集选阈值，两个测试域均沿用同一选择。')
    r.heading('两个模板设置选出的阈值相同')
    rows=[]
    for key,name in SHORT.items():
        a,b=[x for x in summary['thresholds'] if x['class_name']==key]
        rows.append([name,a['val_positive'],a['val_negative'],f(a['val_f1']),f"{a['threshold']:.2f}",f"{b['threshold']:.2f}",a['tied_optima']])
    r.table(['病种','阳性','阴性','最优 F1','单模板','五模板','并列数'],rows,[96,58,58,78,74,74,73])
    r.text('500 张验证图像中，191 位患者有可评测标签，共 357 个有效标签对。每个方法、病种独立测试 0.05 至 0.95 的 19 个阈值，步长 0.05。0.05 至 0.45 的 9 个阈值并列最优，按协议选最大值 0.45。',small)
    r.heading('测试集所有有效标签都被判为阳性')
    rows=[]
    for x in summary['test_f1']:
        if x['class_name']!='Macro':continue
        parts=[y for y in summary['test_f1'] if y['domain']==x['domain'] and y['method']==x['method'] and y['class_name']!='Macro']
        rows.append([DOMAIN[x['domain']],method(x),f(x['fixed_f1']),f(x['adaptive_f1']),f"{x['delta_f1']:+.4f}",f"{sum(y['predicted_positive'] for y in parts)} / {sum(y['valid'] for y in parts)}"])
    r.table(['测试域','方法','F1@0.50','F1@0.45','差值','判阳性 / 有效'],rows,[85,72,84,84,73,113])
    r.text('两种模板在各域的自适应 Macro F1 完全相同。以 CheXpert 为例，748 个有效阳性全被命中，591 个有效阴性也全被误报。该设置的总体灵敏度为 1、特异度为 0。')
    r.text('对有 P 个阳性、N 个阴性的单个病种，全判阳性得到 F1 = 2P / (2P + N)。两种方法、两个域、五个病种的 20 组数值都符合这一公式。F1 上升可由阳性比例解释，不能据此判断模型区分能力提高。',small)
    r.heading('原五例纠错对阈值敏感')
    r.text('五例按 0.50 的判决预先选定。改用 0.45 后，两种模板给出相同判决，0 / 5 仍满足“单模板错、五模板对”。原例保留用于展示阈值附近的翻转，详见组内 adaptive.html。')
    r.text('为同时展示失败情况，另从目标域 208 个变错标签中每病种选一例，排除前五位患者。三例从正确阴性变为误报，两例从正确阳性变为漏判。四例为 AP，一例为 PA。详见组内 regressions.html。',small)
    r.text('主表仍使用 0.50。阈值改变二元判决，不改变模型给出的概率排序，因此 ROC-AUC 和 AP 保持不变。',small)

    r.start('冻结模型复现与同图像对照','本机 CPU 离线推理使用 Python 3.12、PyTorch 2.6.0 和 transformers 4.24.0。冻结 MedCLIP，batch 4，seed 42。')
    r.heading('两次验证集推理与四次测试集复核')
    rows=[]
    for a in replay['runs'].values():
        b=a.get('reference_check')
        rows.append([DOMAIN[a['domain']]+' '+a['split'],method(a),a['rows'],a['valid_labels'],f"{a['elapsed_seconds']:.1f}",f"{b['max_abs_probability_difference']:.2e}" if b else 'NA',b['threshold_disagreements'] if b else 'NA'])
    r.table(['域与划分','提示','患者','有效标签','秒','最大概率差','判决差异'],rows,[103,64,52,77,53,89,73],8)
    r.text(f"4 份测试输出共核对 {verify['test_comparisons']:,} 个概率，最大绝对差 {verify['max_abs_prob_diff']:.2e}，小于复核容差 1e-5。按 0.5 判决有 {verify['decision_changes']} 处不同，其中有效标签 {verify['valid_decision_changes']} 处。验证集为本次新计算，故无正式差值。",small)
    r.text('极少数近同分样本的排序或并列关系有变化。复跑的 CheXpert 单模板和五模板 Macro AUC 比正式值分别低 0.000038 和 0.000014，Macro AP 分别低 0.000060 和 0.000041。两域 F1 均无差异。',small)
    r.heading('相同图像切换模板后，哪些量发生变化？')
    rows=[[DOMAIN[x['domain']],x['feature'],x['n'],f"{x['cosine_mean']:.8f}",f"{x['cosine_std']:.3g}",f"{x['drift_mean']:.3g}",f"{x['max_abs_diff']:.3g}"] for x in drift['same_image']]
    r.table(['测试域','向量','患者','平均余弦','标准差','平均漂移','最大元素差'],rows,[78,45,51,93,73,83,88],8)
    r.text('v 是 512 维图像向量，q 是五类阳性与阴性提示的相似度差，z 为两者拼接的 517 维向量。平均漂移为逐图 1 减余弦再取均值。标准差描述图像间差异。',small)
    ts=[x['cosine_vs_mean'] for x in drift['text'] if x['polarity']=='difference']
    r.text(f'两个测试域的 v 最大元素差均为 0。对每类的阳性减阴性文本向量，单模板与五模板平均向量的余弦范围为 {min(ts):.4f} 至 {max(ts):.4f}。提示改变了文本向量和 q，进而影响决策。')
    r.text('q 的量级相对单位向量 v 很小，所以 z 的余弦即使接近 1，个别概率仍会跨过 0.5。两种方法的图像相似度相同，无法据这两个点估计漂移与 AUC 的相关性。',small)

    r.start('图像子空间与跨域差异','两域各固定 206 位有效患者，种子 42。对每域特征矩阵按列去均值后做 SVD。以下仅比较冻结分支。')
    rows=[]
    for x in drift['svd']:
        if x['method']=='pretrained_5prompts' and x['feature']!='q':
            rows.append([DOMAIN[x['domain']],x['feature'],f"{x['energy_10']:.2%}",f"{x['energy_50']:.2%}",x['dims_90'],f"{x['overlap_vs_single']:.8f}"])
    r.table(['测试域','向量','前 10 维能量','前 50 维能量','90% 维数','与单模板重叠度'],rows,[79,55,95,95,77,110])
    r.text('表中能量为五模板的奇异值平方累计占比。重叠度为两套前 10 个主方向交叉内积矩阵的 Frobenius 范数平方除以 10。q 只有五维，完整空间的重叠度不宜解释为提示无变化。',small)
    r.image(S/'drift/svd_spectra.png',207)
    r.heading('跨域均值差异与同图像漂移分别计算')
    rows=[[method(x),x['feature'],x['source_n'],x['target_n'],f"{x['centroid_l2']:.6g}",f"{x['covariance_frobenius']:.6g}"] for x in drift['domain_gaps'] if x['class_name'].lower()=='all']
    r.table(['提示','向量','源域样本','目标样本','均值欧氏距离','协方差差异'],rows,[77,54,81,81,105,113],8)
    r.text('域间统计使用全部有效测试样本。协方差差异取矩阵之差的 Frobenius 范数。图像向量的跨域均值距离为 0.0557，肺水肿阳性组为 0.0821，在五类中最大。该病种在两域的已标阳性率分别为 37.8% 和 61.9%。这些差异在更换模板前已存在。',small)
    r.text('源域 51 / 206、目标域 200 / 762 位患者有至少两项已标阳性。每病种最多抽 200 名阳性患者，类间仅保留无共同已知阳性的样本对。完整 180 组距离与逐病种均值差见工作簿。',small)

    r.start('补充实验的终端命令与结果','下列四张截图均由 macOS 终端直接截取。08 记录冻结模型推理，04 至 06 记录依赖该输出的分析及核验。')
    r.text('08   六次本地 CPU 推理与冻结检查',small,space=3)
    r.image(OUT/'命令与截图/08_命令与结果.png',160)
    r.text('04   目标域患者配对重采样与源域选阈值',small,space=3)
    r.image(OUT/'命令与截图/04_命令与结果.png',133)
    r.text('05   同图像漂移与子空间对照',small,space=3)
    r.image(OUT/'命令与截图/05_命令与结果.png',128)
    r.text('06   正式预测与本地推理输出核验',small,space=3)
    r.image(OUT/'命令与截图/06_命令与结果.png',151)

    r.start('小组合并参考 · 标注预算与迁移','训练分支使用仓库已发布的 A 组结果，本页不计入 B 的独立复跑次数。冻结方法不使用训练标签。')
    r.image(HOME.parent/'member_a/results/figures/budget_curves.png',275)
    r.text('上图来自 step2/member_a/results/figures/budget_curves.png。横轴表示源域训练标注预算。训练方法在每个预算下均使用三个种子，完整数值见第 6 页。',small)
    r.heading('如何理解 H1 与 H3')
    r.text('H1 关注源域收益能否迁移。在两档预算和两种秩的四个组合中，相比线性探针，LoRA 源域 Macro AUC 高 0.0072 至 0.0116，目标域低 0.0075 至 0.0237。这里比较的是三个种子的均值。')
    r.text('H3 关注少样本设置下的冻结提示。五模板目标域 AUC 点估计更高，但区间包含 0，且源域 AUC 下降。两种冻结方法都没有用 10% 或 100% 的训练标签，无法从重复列出的结果推断少样本预算与提示数量的交互作用。')
    r.heading('结论适用范围')
    r.text('MedCLIP 预训练使用过 MIMIC-CXR 和 CheXpert。源域只取自 p10 患者分片。结论限定在此次下游患者划分，不能声称模型在预训练时从未接触过目标机构。')
    r.text('体位、共病、阳性率与缺失标注在两域均可能不同。病例仅展示与有效标注的符合情况。现有证据无法确定某一项差异造成了模型表现变化。',small)
