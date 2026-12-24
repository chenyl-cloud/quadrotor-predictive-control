"""Render prediction and control figures from saved measurements, without simulator calls."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True, help="New directory for rendered PDFs")
parser.add_argument("--font", type=Path, required=True, help="Chinese sans-serif font file")
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/phase07/D"
args.output.mkdir(parents=True, exist_ok=False)
font_manager.fontManager.addfont(args.font)
font = font_manager.FontProperties(fname=args.font).get_name()
measurements = json.loads((ROOT / "data/figure-inputs/measurements.json").read_text())
plt.rcParams.update({'font.family':[font,'DejaVu Sans'], 'mathtext.fontset':'dejavusans',
                     'font.size':9.6,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
                     'axes.unicode_minus':False,'axes.axisbelow':True,'legend.frameon':False})
B,O,G,K = '#256498','#ac5820','#44806e','#596775'
palette = [B,O,G,'#875a84']
markers=['o','s','^','D']
types=['同分布','空间变化','任务变化','时间变化']
roles={'relative_original':'relative 1700','relative_extended':'relative 5100','anchor_extended':'anchor 5100',
       'absolute_extended':'absolute 5100','direct_deployment':'direct 部署','direct_trained_only':'direct 训练后',
       'nominal':'名义物理','ar4':'AR(4)','fixed_center':'固定中心'}
def read(path):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def save(fig, name):
    fig.savefig(args.output / (name + ".pdf"), bbox_inches="tight", pad_inches=.09,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

def grid(ax,axis='y'):
    ax.grid(axis=axis,color='#e3e8ec',lw=.65)
def points_ci(ax,y,c,scale=1,marker='o',color=B):
    v,lo,hi=[float(c[k])*scale for k in ('difference','low','high')]
    ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt=marker,c=color,capsize=3,lw=1.4)

fig,ax=plt.subplots(figsize=(9.3,3.65))
ax.set(xlim=(0,10),ylim=(-0.15,4.1));ax.axis('off')
def box(x,y,w,h,txt,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec='#7990a2',lw=.8))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',linespacing=1.55)
def arr(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1,color=K))
box(.1,1.43,2.25,.83,'状态、历史与参考\n中心计划及八条脉冲','#eef2f6')
box(3.1,2.05,3.73,.79,'扰动情景 → 物理传播 → 候选代价均值','#e6f0f5')
box(3.1,.94,3.73,.79,'历史、参考与候选指令 → 直接评分','#f6ece2')
box(7.57,1.43,2.17,.83,'选择评分最低候选\n执行前 10 步','#e5efe9')
for y in (2.45,1.34): arr((2.38,1.85),(3.04,y)); arr((6.87,y),(7.52,1.85))
ax.annotate('',xy=(1.225,2.30),xytext=(8.655,2.30),
            arrowprops=dict(arrowstyle='-|>',lw=1.1,ls='--',color=K,
                            connectionstyle='bar,fraction=0.145'))
ax.text(4.94,3.42,'执行前 10 步 → 更新状态与历史 → 重新规划',ha='center',va='center',fontsize=8.8,color=K,
        bbox=dict(fc='white',ec='none',pad=2.5))
ax.plot([.55,2.25],[.50,.50],lw=5,c=O,solid_capstyle='butt');ax.plot([2.25,9.37],[.50,.50],lw=5,c='#bad2df',solid_capstyle='butt')
ax.plot([2.25,2.25],[.40,.60],lw=1,c=K)
ax.text(1.40,.65,'执行前 10 步（0.1 s）',ha='center',va='bottom',fontsize=8.3,color=O)
ax.text(5.81,.65,'本轮预测的共享中心尾段（0.4 s）',ha='center',va='bottom',fontsize=8.3,color=B)
ax.text(.55,.12,'0 s',ha='center');ax.text(2.25,.12,'0.1 s · 重规划边界',ha='center');ax.text(9.37,.12,'0.5 s · 预测时域终点',ha='right')
save(fig,'control_architecture')
j=read(ROOT/'results/phase05/RESULTS.json')
interval=j['control_primary_statistics']['paired_intervals']['group-B-instant']['classical-ar-order4-ridge0.001']
fig,(a,b)=plt.subplots(1,2,figsize=(9,3),layout='constrained')
cc=j['control_method_aggregates']
for i,k in enumerate(cc):
    a.scatter(cc[k]['root_equal_fixed_horizon_cost']['mean'],i,c=palette[0 if i<3 else 1],marker='o' if i<3 else 'D')
a.set_yticks(range(len(cc)),['即时 MLP（'+k.split('seed')[-1]+'）' if 'seed' in k else ('AR(4)' if 'order4' in k else '名义物理') for k in cc]);a.invert_yaxis();a.set_xlabel('24 根平均闭环代价');grid(a,'x')
for i,k in enumerate(['all','id','action','trajectory','wind']): points_ci(b,i,interval[k])
b.set_yticks(range(5),['总体（24 根）','同分布','动作变化','轨迹变化','风变化']);b.invert_yaxis();b.axvline(0,c=K,ls='--',lw=.8);b.set_xlabel('即时 MLP 减 AR(4) 的成本差');grid(b,'x')
save(fig,'temporal_control')
groups=j['prediction_seed_summaries']
classic={r['method']:r['primary']['mean'] for r in j['prediction_rows'] if r['scope']=='all' and r['method'].startswith('classical-')}
group_names={'B-instant':'即时 MLP','B-history_mlp':'历史 MLP','B-gru':'GRU · 1 s，120 根','C-gru-h1-n120':'GRU · 0.01 s，120 根','C-gru-h20-n120':'GRU · 0.2 s，120 根','C-gru-h100-n30':'GRU · 1 s，30 根','C-gru-h100-n60':'GRU · 1 s，60 根'}
classic_names={'classical-ar-order4-ridge0.001':'AR(4) · 120 根','classical-n30-ar-order4-ridge0.001':'AR(4) · 30 根','classical-n60-ar-order4-ridge0.001':'AR(4) · 60 根','classical-harmonic':'历史谐波','classical-hold':'因果风保持','classical-nominal':'名义物理'}
ks=sorted(classic,key=classic.get)+list(group_names)
fig,a=plt.subplots(figsize=(8,4.1),layout='constrained')
for i,k in enumerate(ks):
    val=classic[k] if k in classic else groups[k]['overall']['mean']
    a.plot(val*1000,i,'D' if k in classic else 'o',c=K if k in classic else B)
a.set_yticks(range(len(ks)),[(classic_names|group_names)[k] for k in ks]);a.invert_yaxis();a.axhline(len(classic)-.5,lw=.7,c=K)
a.set_xlabel('0.5 s 端点欧氏误差（mm）');grid(a,'x');save(fig,'temporal_prediction')
fig,a=plt.subplots(figsize=(8,3.45),layout='constrained')
for i,k in enumerate(group_names):
    points_ci(a,i,j['prediction_paired_intervals']['group-'+k]['classical-ar-order4-ridge0.001']['all'],1000)
a.set_yticks(range(len(group_names)),list(group_names.values()));a.invert_yaxis();a.axvline(0,c=K,ls='--',lw=.8);a.set_xlabel('相对 120 根训练的 AR(4) 的端点误差差值（mm）');grid(a,'x');save(fig,'temporal_prediction_intervals')
rows=read(ROOT/'results/phase06/H/CONTROL_ROOTS.csv')
fig,axes=plt.subplots(1,4,figsize=(8.7,2.7),sharey=True,layout='constrained')
for ax,st,name in zip(axes,['id','space','task','time'],types):
    vals=[(float(r['relative'])-float(r['nominal']))*1000 for r in rows if r['slice']==st]
    ax.scatter(range(1,10),vals,color=B,s=20);ax.axhline(0,c=K,lw=.6);ax.axhline(np.mean(vals),c=O,ls='--',lw=1.1)
    ax.set(title=name,xlabel='环境编号',xticks=[1,3,5,7,9]);grid(ax)
axes[0].set_ylabel(r'配对成本差（$10^{-3}$）');save(fig,'spatial_test1_differences')
fig,a=plt.subplots(figsize=(7.5,2.55),layout='constrained')
for i,k in enumerate(['nominal','fixed_center','anchor','absolute','relative','direct']):
    val=np.mean([float(r[k]) for r in rows])
    a.plot(i,val,'D' if i<2 else 'o',c=K if i<2 else B)
    a.annotate(f'{val:.6f}',(i,val),xytext=(0,6),textcoords='offset points',ha='center',va='bottom',fontsize=7.6,color='#243240')
a.margins(y=0.25);a.set_xticks(range(6),['名义物理','固定中心','anchor','absolute','relative','direct']);a.set_ylabel('平均闭环代价');grid(a);save(fig,'spatial_test1_costs')

contrasts=read(D/'CONTRASTS.csv')
fig,axes=plt.subplots(3,1,figsize=(8,5.8),gridspec_kw={'height_ratios':[4.5,1.05,2]},layout='constrained')
for ax,ids,factor,title in zip(axes,[[0,1,2,3,7],[4],[5,6]],[1000,1000,1],['（a）模型间比较','（b）相对代价与固定中心','（c）直接评分与固定中心']):
    labels=[]
    for y,i in enumerate(ids):
        r=contrasts[i];m,c=r['comparison'].split('_minus_');labels.append(roles[m]+' − '+roles[c])
        v,lo,hi=[float(r[k])*factor for k in ['mean_difference','ci95_low','ci95_high']]
        ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=O if i==0 else B,mfc=O if i==0 else 'white',lw=1.3,capsize=3)
    ax.axvline(0,color=K,lw=.8,ls='--');ax.set_yticks(range(len(ids)),labels);ax.set_ylim(len(ids)-.5,-.5)
    ax.set_title(title,loc='left');ax.set_xlabel('配对成本差'+(r'（$10^{-3}$）' if factor==1000 else ''));grid(ax,'x')
axes[0].legend(handles=[Line2D([],[],marker='o',c=O,ls='',label='主比较'),Line2D([],[],marker='o',mfc='white',c=B,ls='',label='次比较')],loc='upper center',bbox_to_anchor=(.56,1.29),ncol=2)
save(fig,'spatial_test2_contrasts')
roots=read(D/'ROOT_COSTS.csv')
fig,a=plt.subplots(figsize=(8.8,4.4),layout='constrained')
for i,role in enumerate(roles):
    for h,(st,m,col) in enumerate(zip(['id','space','task','time'],markers,palette)):
        v=[float(r['fixed_horizon_cost']) for r in roots if r['slice']==st and r['role']==role];assert len(v)==12
        a.scatter(v,i+(h-1.5)*.17+np.linspace(-.034,.034,12),c=col,marker=m,s=17,label=types[h] if i==0 else None)
    a.scatter(np.mean([float(r['fixed_horizon_cost']) for r in roots if r['role']==role]),i,c='black',marker='|',s=100,label='48 根均值' if i==0 else None)
a.set_xscale('log');a.set_xticks([.05,.1,.2,.5,1,2],['0.05','0.1','0.2','0.5','1','2']);a.xaxis.set_minor_formatter(ticker.NullFormatter())
a.set_yticks(range(len(roles)),list(roles.values()));a.invert_yaxis();a.set_xlabel('闭环代价（对数坐标）');grid(a,'x');a.legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,1));save(fig,'spatial_test2_roots')
cases=read(D/'CASE_COSTS.csv')
rc={(r['root'],r['role']):float(r['fixed_horizon_cost']) for r in roots}
delta={r:rc[r,'relative_extended']-rc[r,'fixed_center'] for r,k in rc if k=='relative_extended'}
median=float(np.median(list(delta.values())))
distance=min(abs(v-median) for v in delta.values())
root=min(k for k,v in delta.items() if abs(abs(v-median)-distance)<=1e-14)
fig=plt.figure(figsize=(9.3,4.8),layout='constrained')
outer=fig.add_gridspec(1,2,width_ratios=(1,1.25),wspace=0.20)
a=fig.add_subplot(outer[0,0])
right=outer[0,1].subgridspec(4,1,hspace=0.14)
waxes=[]
for i in range(4):
    ax=fig.add_subplot(right[i,0],sharex=waxes[0] if waxes else None);waxes.append(ax)
components=measurements['role_components']
methods=['fixed_center','nominal','relative_extended'];xx=np.arange(3);bottom=np.zeros(3)
for lab,keys,col,hatch in [('位置',['position'],B,''),('速度与终端',['velocity','terminal'],'#b9c6ce','//'),('动作变化',['action'],O,'..')]:
    v=np.array([sum(components[m][k] for k in keys) for m in methods])
    a.bar(xx,v,bottom=bottom,color=col,hatch=hatch,edgecolor='white',lw=.5,label=lab);bottom+=v
assert np.allclose(bottom,[components[m]['total'] for m in methods])
a.set_xticks(xx,['固定中心','名义物理','relative\n5100']);a.set_ylabel('闭环代价');a.set_title('（a）48 个环境的成本构成',loc='left');grid(a)
a.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.18),fontsize=8)
cand_labels={0:'中心',1:'+总推力',2:'−总推力',3:'+滚转',4:'−滚转',5:'+俯仰',6:'−俯仰',7:'+偏航',8:'−偏航'}
selected_segments={}
for role,lc,ls in [('fixed_center',K,'--'),('relative_extended',B,'-')]:
    row=next(r for r in cases if r['root']==root and r['role']==role and (role=='fixed_center' or r['seed']=='7101'))
    u = np.asarray(measurements["issued_commands"][row["role"]])
    assert u.shape == (31, 4)
    if role == "relative_extended":
        for step,tspan in [(200,'1.00-1.10'),(210,'1.10-1.20'),(220,'1.20-1.30')]:
            request = measurements["selected"][str(step)]
            cidx = request["index"]
            np.testing.assert_allclose(u[step-200:step-190], request["commands"], atol=1e-12, rtol=0)
            selected_segments[tspan]={'step':step,'selected_index':cidx,'label':cand_labels[cidx]}
    # Skip 100 common-prefix steps. The next 100 steps are the first scored second.
    for i,ax in enumerate(waxes):
        ax.plot(np.arange(100,131)/100,u[:,i],ls,c=lc,label=roles[role],lw=1.15)
for i,ax in enumerate(waxes):
    for x in [1,1.1,1.2,1.3]: ax.axvline(x,c='#a7b1ba',ls=':',lw=.7)
    ax.set_ylabel('电机 '+str(i+1),fontsize=8);ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3));ax.margins(y=0.14);grid(ax)
    ax.tick_params(labelbottom=i==3,labelsize=7)
for t0,tspan in [(1.05,'1.00-1.10'),(1.15,'1.10-1.20'),(1.25,'1.20-1.30')]:
    seg=selected_segments[tspan]
    waxes[0].text(t0,1.03,f"候选 {seg['selected_index']}（{seg['label']}）",transform=waxes[0].get_xaxis_transform(),ha='center',va='bottom',fontsize=7.2,color=B)
waxes[0].set_title('（b）已发转速指令（rad/s）',loc='left',pad=22)
waxes[0].legend(ncol=2,fontsize=7.5,loc='lower right',bbox_to_anchor=(1,1.28))
waxes[-1].set_xlabel('计分时间（s）');save(fig,'replanning_costs')
ab=read(ROOT/'results/phase06/F/ABLATION_DIFFERENCES.csv')
conds=['id_lissajous_w010','weight_lissajous_w015','weight_lissajous_w030','goal_circle_w015','goal_circle_w030']
vs=np.array([[float(next(r['mean_paired_difference'] for r in ab if r['ablation']==k and r['condition']==c))*1e6 for c in conds] for k in ['no_probability','no_relative','no_history','independent_candidates']])
fig,a=plt.subplots(figsize=(8.2,3.2),layout='constrained');lim=np.max(abs(vs));norm=colors.SymLogNorm(linthresh=2,vmin=-lim,vmax=lim)
im=a.imshow(vs,cmap='RdBu_r',norm=norm,aspect='auto')
a.set_xticks(range(5),['八字形\n0.01','八字形\n0.015','八字形\n0.03','圆形\n0.015','圆形\n0.03']);a.set_yticks(range(4),['去概率锚','去相对代价项','去历史','候选独立采样'])
for (i,k),v in np.ndenumerate(vs): a.text(k,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>20 else '#16202a')
a.set_xlabel('参考轨迹与动作变化权重');cb=fig.colorbar(im,ax=a,ticks=[-300,-30,-3,0,3,30,300]);cb.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'));cb.set_label(r'相对基准的 $G$ 差（$10^{-6}$）');save(fig,'development_ablations')
rows=read(ROOT/'results/phase06/G/CONTROL_SECONDARY_GROUPS.csv')
fig,axes=plt.subplots(2,3,figsize=(9.7,4.7),sharex=True,sharey='row',layout='constrained')
syms={'S4':('4 情景','o'),'S16':('16 情景','s'),'adaptive':('自适应','^'),'smooth':('近优平滑','D'),'reuse20':('复用 0.2 s','x')}
for col,(role,title) in enumerate(zip(dict.fromkeys(r['role'] for r in rows),['relative · 7101','开发选定经典','名义物理'])):
    for r in rows:
        if r['role']!=role or not r['mean_root_reaction_p95']: continue
        mode,cond=r['condition'].split('-');delay=mode=='delay';ax=axes[0 if delay else 1,col]
        # Nested hollow markers retain visibility for coincident strategies.
        idx=list(syms).index(cond);mark=syms[cond][1]
        ax.plot(float(r['mean_root_reaction_p95'])*1000,float(r['mean_cost']),marker=mark,ls='',ms=10-idx,mfc='none',mec=O if delay else B,mew=1)
    axes[0,col].set_title(title)
    for ax in axes[:,col]: ax.axvline(100,c=K,ls='--',lw=.8);grid(ax)
    axes[1,col].set_xlabel('根内 p95 的均值（ms）',fontsize=8)
axes[0,0].margins(y=0.18);axes[1,0].margins(y=0.16)
axes[0,0].set_ylabel('计入时延\n闭环代价');axes[1,0].set_ylabel('暂停时钟\n闭环代价')
fig.legend(handles=[Line2D([],[],ls='',marker=m,mfc='none',c=K,label=n) for n,m in syms.values()],loc='outside lower center',ncol=5)
save(fig,'development_quality_time')
curves=read(ROOT/'results/phase07/B/learning_curves_final.csv');assert len(curves)==576
sel={r['job']:int(r['extended_selected_step']) for r in read(ROOT/'results/phase07/B/BUDGET_COMPARISON.csv')}
fig,axes=plt.subplots(2,2,figsize=(8.5,5.5),layout='constrained')
for ax,fam in zip(axes.flat,['anchor','absolute','direct','relative']):
    for seed,ls,col in zip([7101,7102,7103],['-','--','-.'],palette):
        sub=[r for r in curves if r['family']==fam and int(r['seed'])==seed]
        x=[int(r['step']) for r in sub];v=[1e5*float(r['gain']) for r in sub];assert len(v)==48
        ax.plot(x,v,c=col,ls=ls,label='种子 '+str(seed),lw=1.1);i=x.index(sel[f'{fam}-seed{seed}']);ax.scatter(x[i],v[i],c=col,s=20)
    if fam=='direct':
        ax.set_yscale('symlog',linthresh=1);ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: '%g'%x))
    ax.set_title(fam,loc='left');ax.axvline(1700,c=K,ls='--',lw=.75);ax.axvline(3400,c=K,ls=':',lw=.65)
    ax.set_xticks([400,1700,3400,5100]);ax.set_xlabel('训练更新次数');ax.set_ylabel(r'开发集 $G$（$10^{-5}$）');grid(ax)
axes[0,0].legend(fontsize=7);save(fig,'training_budget_curves')

def pow10_fmt(y,_):
    if y<=0: return ''
    e=int(round(np.log10(y)))
    if not np.isclose(y,10.**e,rtol=1e-3): return ''
    return rf'$10^{{{e}}}$'
p1=measurements['development_position_rmse_m']
fig,axes=plt.subplots(1,2,figsize=(8.8,3.7),sharey=True,layout='constrained')
seeds=[2026101806,2026101807,2026101808]
models=['linear','symbolic_rk4','urdf_rk4']+[f'mlp_{s}' for s in seeds]
labels=['悬停线性化','符号非线性','URDF 非线性']+[f'MLP（种子 {i}）' for i in (1,2,3)]
for ax,part,name in zip(axes,['train','dev'],['训练轨迹（40 条）','开发轨迹（10 条）']):
    hs=[1,5,10,20,40]
    for i,(model,label,ls,mark) in enumerate(zip(models,labels,['--','-','-.','-',':','--'],['x','o','+','s','^','D'])):
        ax.plot(np.array(hs)*.02,[p1[part][str(h)][model]*1000 for h in hs],marker=mark,ms=4,lw=1.1,ls=ls,label=label)
    ax.set_yscale('log');ax.yaxis.set_major_locator(ticker.LogLocator(base=10,numticks=10));ax.yaxis.set_major_formatter(ticker.FuncFormatter(pow10_fmt));ax.set(title=name,xlabel='预测时距（s）');grid(ax)
axes[0].set_ylabel('位置均方根误差（mm）');fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=8);save(fig,'p1_nonlinear')
ev=read(ROOT/'results/phase01/confirmation_summary.json')['primary']['comparisons']
fig,a=plt.subplots(figsize=(8.3,2.7),layout='constrained')
for i,s in enumerate(seeds):
    r=ev[f'mlp_{s}'];v=r['mean_difference_m']*1000
    for key,style,lw in [('bonferroni_98_333_interval_m',O,1),('pointwise_95_interval_m',B,3)]:
        lo,hi=np.array(r[key])*1000
        a.hlines(i,lo,hi,color=style,lw=lw,label=('逐项 95%' if style==B else 'Bonferroni 98.33%') if i==0 else None)
    a.scatter(v,i,color='#243240',s=18,zorder=3)
a.set_yticks([0,1,2],['MLP（种子 1）','MLP（种子 2）','MLP（种子 3）']);a.invert_yaxis();a.axvline(0,color=K,ls='--',lw=.8);grid(a,'x');a.set_xlabel('相对符号非线性的 0.8 s 端点位置 RMSE 差（mm）');a.legend(loc='best',fontsize=8);save(fig,'p1_intervals')
summary=read(ROOT/'results/phase03/study_summary.json')
ks=[0,1,2,3,5,10]
width=[np.median([b-a for a,b in measurements['intervals'][f'k{k:02}']])*1000 for k in ks]
diff=[measurements['max_endpoint_difference_m'][str(k)]*100 for k in ks]
fig,axs=plt.subplots(1,3,figsize=(9.4,2.95),layout='constrained')
for ax,y,ylab in zip(axs[:2],[width,diff],['相容参数宽度中位数（ms）','端点位置最大差（cm）']):
    ax.plot(ks,y,'o-',c=B,ms=4);ax.set_xticks(ks);ax.set(xlabel='历史长度（20 ms/步）',ylabel=ylab);grid(ax)
axs[0].set_yscale('log');axs[0].yaxis.set_major_locator(ticker.LogLocator(base=10,numticks=10));axs[0].yaxis.set_major_formatter(ticker.FuncFormatter(pow10_fmt));axs[1].axhline(5,c=K,ls='--',lw=.8);axs[1].text(9.8,5.25,'5 cm 设计参考',ha='right',va='bottom',fontsize=7.5,color=K)
per=summary['primary_effect']['per_instance'];assert len(per)==24
axs[2].scatter(range(1,25),[r['point'] for r in per],facecolors='none',edgecolors=B,label='点估计',s=25)
axs[2].scatter(range(1,25),[r['set'] for r in per],c=O,marker='x',label='相容集合',s=15)
axs[2].set(xlabel='独立实例',ylabel='平均事后后悔值');axs[2].legend(fontsize=8);grid(axs[2]);save(fig,'p3_results')
