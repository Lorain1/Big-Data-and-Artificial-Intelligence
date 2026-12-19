"""从真实结果文件生成第五章材料及图表，不填造隐藏测试成绩。"""
from common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def table(rows,columns):
    lines=['| '+' | '.join(label for key,label in columns)+' |','| '+' | '.join('---' for _ in columns)+' |']
    for row in rows:
        vals=[]
        for key,_ in columns:
            v=row.get(key,'—');vals.append(f'{v:.5f}' if isinstance(v,float) else str(v))
        lines.append('| '+' | '.join(vals)+' |')
    return '\n'.join(lines)

def main():
    audit=read('results/data_audit.json');env=read('results/environment.json');cfg=read('configs/experiment.json')
    records=read('results/model_comparison.json');sel=read('results/selection.json');hold=read('results/holdout_metrics.json')
    final=read('models/final_metadata.json');checks=read('results/submission_checks.json');sp=load_split()
    chosen=sel['selected'];r1,r2=records;winner=next(r for r in records if r['version']==chosen)
    y=np.load(DATA/'train_y.npy',mmap_mode='r');va=sp['validation'];te=sp['holdout']
    preds={r['version']:np.load(ROOT/f'results/{r["version"]}_validation_predictions.npy') for r in records}
    hp=np.load(ROOT/'results/holdout_predictions.npy')
    plt.rcParams.update({'font.size':10,'figure.dpi':140})
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    hour_rows=[]
    for r in records:
        profile=np.abs(preds[r['version']]-y[va]).mean(axis=0)
        axs[0].plot(np.arange(1,97),profile,label=f'{r["version"]} {r["model"]} validation')
        hour_rows.extend({'split':'validation','version':r['version'],'hour':j+1,'mae':float(v)} for j,v in enumerate(profile))
    hprofile=np.abs(hp-y[te]).mean(axis=0)
    axs[0].plot(np.arange(1,97),hprofile,'--',label=f'{chosen} internal holdout')
    hour_rows.extend({'split':'holdout','version':chosen,'hour':j+1,'mae':float(v)} for j,v in enumerate(hprofile))
    axs[0].set(xlabel='Forecast hour',ylabel='MAE (original scale)');axs[0].legend(fontsize=8)
    xx=np.arange(4)
    for k,r in enumerate(records):axs[1].bar(xx+(k-.5)*.32,[r[f'mae_{a+1}_{a+24}'] for a in [0,24,48,72]],width=.32,label=r['version'])
    axs[1].set(xticks=xx,xticklabels=['1-24','25-48','49-72','73-96'],xlabel='Forecast hours',ylabel='Validation MAE')
    axs[1].legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    fig.tight_layout();fig.savefig(ROOT/'figures/04_error_comparison.png');plt.close(fig)
    pd.DataFrame(hour_rows).to_csv(ROOT/'results/hourly_errors.csv',index=False)
    positions=np.argsort(te)[:3]
    fig,axs=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for ax,pos in zip(axs,positions):
        ax.plot(np.arange(1,97),y[te[pos]],label='Observed target',lw=1.5)
        ax.plot(np.arange(1,97),hp[pos],label=f'{chosen} prediction',lw=1.2)
        ax.set_title(f'Internal holdout sample {te[pos]}');ax.set_ylabel('Oil temperature');ax.legend(fontsize=8)
    axs[-1].set_xlabel('Forecast hour');fig.tight_layout();fig.savefig(ROOT/'figures/05_holdout_examples.png');plt.close(fig)
    hist=pd.read_csv(ROOT/'results/V2_training_history.csv');treehist=read('results/V1_history.json')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    axs[0].plot(hist.epoch,hist.train_mae,label='GRU training');axs[0].plot(hist.epoch,hist.validation_mae,label='GRU validation')
    axs[0].axvline(r2['best_epoch'],color='gray',ls='--',label='Selected epoch');axs[0].set(xlabel='Epoch',ylabel='MAE (original scale)');axs[0].legend()
    ds=next(iter(treehist.values()));series=next(iter(ds.values()))
    axs[1].plot(np.arange(1,len(series)+1),series);axs[1].axvline(r1['best_iteration'],color='gray',ls='--')
    axs[1].set(xlabel='LightGBM iteration',ylabel='Validation MAE')
    fig.tight_layout();fig.savefig(ROOT/'figures/06_training_curves.png');plt.close(fig)
    cols=[('version','版本'),('model','模型'),('mae','验证MAE'),('rmse','验证RMSE'),('training_seconds','训练秒数'),('validation_inference_seconds','验证推理秒数')]
    blocks=[('version','版本')]+[(f'mae_{a+1}_{a+24}',f'{a+1}—{a+24}小时MAE') for a in [0,24,48,72]]
    delta=r2['mae']-r1['mae'];relative=delta/r1['mae']*100
    desc=audit['training_only_statistics'];mode=audit['training_mode']
    gain=pd.read_csv(ROOT/'results/V1_feature_importance.csv').head(5)
    top='、'.join(gain.feature.tolist())
    reason=('GRU的验证MAE明显更低，按预先设定规则选择V2。' if chosen=='V2' else
            'LightGBM的验证MAE更低，或与GRU的差距处于预先设定的1%范围内，因此选择较简单的V1。')
    explanation=('显式模式状态配合递归隐藏状态，在本次划分上比有限手工统计更有效地表达了跨时刻依赖。该解释是结合结构与验证结果的推测，未做消融实验验证。' if delta<0 else
                 '在本次训练预算和单次划分下，GRU没有超过手工时序特征基线；可能与优化难度、隐藏状态容量及训练轮数有关，现有实验不能区分这些因素。')
    runtime='；'.join(f'{k} {v}' for k,v in env['versions'].items())
    report=f'''# 第五章 油温时序

## 5.1 任务理解

本实验根据已下达的调度计划预测变压器未来96小时的仿真油温。有标签样本13,673个，隐藏测试样本3,389个；输入形状为168×6，目标形状为96。六列依次为负荷水平、冷却强度、负荷扰动、环境温度预报、运行模式指令和辅助热负荷。连续变量为相对量，不能将负值直接理解成不合法的物理负荷。

计划在下达96小时后生效。按输入顺序，第1—72行对应已生效计划，第73—168行对应未来第1—96小时的计划。所有这些计划在预测时都已知，输入不包含历史真实油温。模型输出第j项与输入第72+j行的生效时刻对应（这里采用从1开始的行号）。

v5首行给出初始模式，+1为高热负荷模式，-1为常规模式，0表示无新指令，沿用此前状态。我们逐样本前向延续该状态；不能把0当作第三种运行模式，也不能把不同样本拼成连续记录。

主要指标为原始油温尺度的MAE，即所有样本、所有96个预测位置绝对误差的平均；RMSE为辅助指标。隐藏测试共有325,344个位置，各位置权重相同。样本编号只用于对齐，不作为特征。测试集不参与拟合、模型选择或统计特征构建；每个预测仅依赖该样本输入及训练确定的参数。

任务依据为原始作业PPT与学生包README。README标题写“实验四”，而本次目录和综合模板均将油温任务列为第五章，因此报告采用第五次实验编号，不改变数据和预测规则。

## 5.2 算法设计

数据核查中，三个数组均为float32，形状与说明一致，未发现NaN或无穷值。完整训练输入的完全重复超额数为{audit['exact_duplicate_excess']}，全序列按三位小数取整后的重复超额数为{audit['rounded_3dp_duplicate_excess']}。这不能证明不存在其他形式的同源依赖。有限的尾部数值保留，不任意裁剪或删除样本；没有检查测试分布或训练与测试之间的相似度。

先用不含标签的完整输入指纹固定分组划分，再开展用于设计的EDA。随机种子为42，训练/验证/内部留出测试分别为{len(sp['train'])}/{len(va)}/{len(te)}个样本，约80%/10%/10%。相同指纹不能跨集合；划分索引保存在`results/split_indices.npz`。验证目标用于早停和方案选择；内部测试目标在选择文件冻结并保存指纹后，仅对选中的模型进行最终评估。没有基于内部测试结果继续优化。

训练子集EDA显示，五个连续输入变量的中位数接近0。目标油温范围为{desc['target']['min']:.3f}—{desc['target']['max']:.3f}，中位数为{desc['target']['median']:.3f}。初始高热负荷模式比例为{mode['initial_positive_fraction']:.2%}，每段记录平均实际模式切换{mode['mean_actual_switches']:.3f}次，后续非零指令平均{mode['mean_nonzero_later_commands']:.3f}次，二者不同是因为重复指定原模式不构成实际切换。由此保留原始指令、实际状态和观测窗口内状态持续时间；初始状态在观测之前已持续多久未知，持续时间并非真实总时长。

![训练输入分布](figures/01_input_distributions.png)

![训练目标分布与逐时分位数](figures/02_target_profile.png)

![训练子集按原编号取最小三个样本的计划与油温](figures/03_training_examples.png)

跨样本的目标中位数和10%—90%分位带随预测步数变化较小，而单个样本常有连续上升、下降及拐点；因此总体稳定不等于个体无需预测，也不适合仅依赖统一时间趋势。计划变量变化与油温变化并非逐点同步，这支持尝试历史平滑和状态记忆，但这些观察不能据此断言已验证真实设备中的物理因果关系。热惯性只是构建平滑历史特征和递归模型的设计动机。

V1采用共享LightGBM逐时回归。先按原始样本划分，再将每段记录展开为96行，训练展开后共{len(sp['train'])*96:,}行，每行{r1['feature_count']}个特征。特征包括当前生效计划、实际模式、模式持续步数、预测位置、1/6步滞后、6/24/72步窗口均值、时间常数12/48步的指数平滑、初始和当前时刻模式、负荷与冷却/模式交互及负荷平方。窗口和指数平滑只沿单个样本的生效顺序计算；窗口不足时用已观测前缀，指数平滑由第一条观测初始化。由于连续变量是相对量，平方与乘积只作为统计候选特征，不宣称等于真实热功率。LightGBM不做输入或目标标准化。

V1使用MAE目标，学习率{cfg['tree']['learning_rate']}、{cfg['tree']['num_leaves']}叶、最大{cfg['tree']['n_estimators']}轮、早停耐心{cfg['tree']['early_stopping_rounds']}轮，最优为{r1['best_iteration']}轮。其余参数保存在`configs/experiment.json`，不进行网格搜索。

V2采用单层GRU。输入为6列原始计划加实际模式和log(1+观测持续步数)，共8维。GRU隐藏维度{cfg['gru']['hidden_size']}，前72步建立状态，后96步的隐藏状态经线性层、SiLU和输出层逐时回归；另有当前8维输入的线性支路。隐藏状态在每个样本开始时重置，不跨样本传播；不输入任何真实油温，也不使用教师强制。

V2的输入每维均值和标准差以及目标的整体均值和标准差仅由训练子集拟合，预测后恢复原尺度。使用AdamW、学习率{cfg['gru']['learning_rate']}、权重衰减{cfg['gru']['weight_decay']}、批量{cfg['gru']['batch_size']}、L1损失和梯度范数裁剪1.0。最大{cfg['gru']['max_epochs']}轮、早停耐心{cfg['gru']['patience']}轮，训练时间预算{cfg['gru']['time_budget_seconds']}秒，每轮完成后检查时间。实际运行{r2['epochs_run']}轮，最优第{r2['best_epoch']}轮，停止原因为`{r2['stop_reason']}`。

Python、NumPy、PyTorch随机种子均设为42；DataLoader使用固定种子的独立生成器，PyTorch启用确定性算法，cuDNN benchmark关闭，LightGBM启用deterministic。不同平台或库版本仍可能产生细小浮点差异。

实际环境：Python {env['python'].split()[0]}；{env['platform']}；处理器{env['processor']}；逻辑CPU {env['logical_cpu_count']}个；内存{env['ram_gib']:.2f} GiB；训练设备{env['device']}；计算线程数{cfg['threads']}。依赖：{runtime}。依赖安装在项目`.deps/`，缓存位于项目`.cache/`，没有修改全局Python包。

## 5.3 实验结果

以下均为实际运行结果，MAE/RMSE使用原始目标尺度。训练时间为模型拟合/迭代时间；V1特征构建另耗时{r1['feature_seconds']:.2f}秒。V1验证推理时间使用预先构建的特征，V2包含批次特征转换和反标准化，因此两者不是完全同口径的纯计算速度基准。

{table(records,cols)}

验证集按预测时段的误差如下：

{table(records,blocks)}

![逐时MAE与分段验证MAE](figures/04_error_comparison.png)

LightGBM在最后24小时的验证MAE为{r1['mae_73_96']:.5f}，高于前24小时的{r1['mae_1_24']:.5f}；GRU四段误差均处在{min(r2[f'mae_{a+1}_{a+24}'] for a in [0,24,48,72]):.5f}—{max(r2[f'mae_{a+1}_{a+24}'] for a in [0,24,48,72]):.5f}之间，改善并非只来自某一段。由于未来计划本来已知，本任务的预测跨度增加并不必然带来与未知未来输入预测相同的误差增长。

模型选择只看验证集：默认选MAE更低者；差距在GRU MAE的1%以内时选LightGBM，作为预先规定的简单性偏好。{reason}

选中的重训前模型{chosen}在1,368个内部留出样本上的MAE为**{hold['mae']:.5f}**，RMSE为**{hold['rmse']:.5f}**；含特征构建的推理耗时{hold['inference_including_features_seconds']:.2f}秒。四段MAE依次为{hold['mae_1_24']:.5f}、{hold['mae_25_48']:.5f}、{hold['mae_49_72']:.5f}、{hold['mae_73_96']:.5f}。没有评估其他候选模型的内部测试成绩。

![内部测试固定样本真实与预测曲线](figures/05_holdout_examples.png)

代表性曲线采用内部测试原编号最小的三个样本（{', '.join(map(str,te[positions]))}），选择规则与预测误差无关，未挑选最好结果。完整逐时误差保存为`results/hourly_errors.csv`。

最终使用全部13,673个有标签样本重新训练{chosen}，固定{'树数量为'+str(final.get('fixed_iterations')) if chosen=='V1' else '训练轮数为'+str(final.get('fixed_epochs'))}，该数值来自此前验证结果。全量重训耗时{final['refit_training_seconds_including_features']:.2f}秒。若使用GRU，标准化参数在全量有标签数据上重新拟合，不保留之前子集的标准化参数。

内部测试成绩仅属于重训前的模型，不是全量重训模型的独立测试成绩。最终模型的教师隐藏测试MAE未知，不能虚构教师评分或排行榜成绩。

正式`submission.csv`经程序核查：UTF-8编码，3,389行数据、97列，表头和编号0—3388与模板一致，96列预测均为有限数值，无额外索引列，油温为原始尺度。生成预测及写出检查共耗时{checks['full_submission_inference_and_write_seconds']:.2f}秒。已验证保存的推理器对批次组合及样本顺序不敏感（浮点容差内），没有向教师或平台自动提交。

## 5.4 算法各版本改进方法与效果

V1是基于显式时间窗口和模式延续的传统机器学习基线。它用少量有解释的历史摘要表达热惯性，避免96个独立模型。特征增益排名靠前的有：{top}。增益是模型内的使用量描述，不是因果贡献，也不能代替消融实验。

V2是一次替代建模方案的改进尝试：用递归隐藏状态替代主要依赖人工窗口的历史表达，目标是学习跨时刻依赖。两版使用完全相同的样本划分和原尺度指标，但特征表达、结构与优化方式同时改变，不能把结果差异归因于其中某一个因素，也不能称为严格的单因素消融。

相对V1，V2的验证MAE变化为{delta:+.5f}（{relative:+.2f}%），负值表示误差降低。{explanation} {reason}两版的配置、权重和训练记录均已保留。

![GRU训练与验证曲线及LightGBM验证曲线](figures/06_training_curves.png)

本次共两版正式模型，没有开展V3、复杂集成、交叉验证、多种子重复或大量参数搜索。两版最优轮数都达到预设上限，说明不能据此断言已充分收敛或达到最优性能；本次以有限成本完成合理预测为目标，不继续扩展轮数。已完成一个基线和一次有明确动机的替代建模尝试，并完成独立留出评估，因此结束优化。

实验局限包括：只有一次数据划分，不能据此估计跨划分稳定性；输入指纹检查不能排除全部同源依赖；初始模式真实持续时长未知；缺少真实历史油温导致初始热状态只能由计划推断；未做逐特征或逐结构消融；教师隐藏测试误差未知。上述限制均不能通过展示个别预测曲线消除。

执行过程中，曾因依赖未安装完成导致一次核查中止，以及因LightGBM底层文件接口不支持中文路径导致首次训练完成后保存失败。修复后使用完全相同的V1配置重跑，不计为额外算法版本。完整工程重试说明见`results/execution_notes.json`。

复现入口、依赖和文件说明见`README.md`；原始任务与数据保留在原位置，未改写。代码归档准备了`.gitignore`，本次没有创建或上传GitHub仓库。
'''
    (ROOT/'FINAL_EXPERIMENT_REPORT.md').write_text(report,encoding='utf-8')
    requirements='\n'.join(f'{name}=={version}' for name,version in env['versions'].items())+'\n'
    (ROOT/'requirements.txt').write_text(requirements,encoding='utf-8')
    print('Report and six figures ready.',flush=True)

if __name__=='__main__':main()
