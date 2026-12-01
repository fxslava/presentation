"""English 1080p media for the 15-slide OSCAR / KVarN review.

Preserves all Russian source assets. Data and QA go in review_build/en,
English media in review_en_assets. Every movie has 50 final hold frames.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, SymLogNorm
from matplotlib.patches import Rectangle
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.linalg import hadamard
from PIL import Image
import review_animations as base
from review_animation_scenes_v3 import orthogonal_path

ROOT=Path(__file__).resolve().parent
QA=ROOT/'review_build'/'en'
ASSETS=ROOT/'review_en_assets'
QA.mkdir(parents=True,exist_ok=True);ASSETS.mkdir(exist_ok=True)
GOLD,TEAL,WHITE,MUTED,BG,RED=base.GOLD,base.TEAL,base.WHITE,base.MUTED,base.BG,base.RED
SPECS={'quant_stage1_uniform':8,'quant_stage2_lloydmax':12,
       'quant_stage3_vq_packing':10,'oscar_spectral_vs_hadamard':5.5,
       'kvarn_temporal_scores':12,'pipeline_step1_2_oscar_kvarn':12,
       'pipeline_step3_vq_dedicated':10}
SLIDES=dict(zip(SPECS,[4,5,6,7,8,10,11]))
base.QA=QA;base.ROOT=ASSETS;base.SPECS=SPECS
smooth,nearest,grid_code,qblock,balance=base.smooth,base.nearest,base.grid_code,base.qblock,base.balance
font=Path('C:/Windows/Fonts/calibri.ttf')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    font_manager.fontManager.addfont('C:/Windows/Fonts/calibrib.ttf')

class Scene(base.Scene):
    def __init__(self,name,title,subtitle=''):
        super().__init__(title,subtitle)
        # Match the supplied static background's complete logo bounds.
        # Match the saved static slide, including the template's cover crop.
        # Complete rendered logo bounds: [42,41,241,87] on 1440 x 810.
        x,y,w,h=42/1440,41/810,199/1440,46/810
        a=self.fig.add_axes([x,1-y-h,w,h]);a.imshow(Image.open(ROOT/'huawei_logo_review.png'));a.axis('off')
        self.fig.text(.908,.950,f'{SLIDES[name]:02} / 15',fontsize=12.5,color=MUTED,va='top')
        for artist in self.fig.findobj(match=lambda a: isinstance(a,plt.Text)):
            artist.set_fontfamily('Calibri')
        plt.rcParams['font.family']='Calibri'

def prepare():
    # Regenerate the established deterministic data without changing RU assets.
    base.prepare()
    with np.load(QA/'synthetic_data.npz') as f:d={k:f[k] for k in f.files}
    train=d['y'][:18000]
    sigma=float(np.sqrt(np.mean(train**2)))
    pooled=np.abs(train.ravel());cent=np.array([.45,1.51])*sigma
    for _ in range(80):
        split=cent.mean();cent=np.array([pooled[pooled<split].mean(),pooled[pooled>=split].mean()])
    levels=np.r_[-cent[::-1],cent]
    lm=grid_code([levels,levels])
    rng=np.random.default_rng(20261201)
    vq=kmeans2(train,16,iter=80,minit='++',rng=rng)[0]
    _,order=linear_sum_assignment(((lm[:,None]-vq[None])**2).sum(2));vq=vq[order]
    d['lm']=lm;d['vq']=vq;d['shared_lm_levels']=levels
    # A separate isotropic coded block for the dedicated VQ slide.
    # Antithetic samples give exactly zero means. Dual RMS scaling preserves
    # that property and produces unit RMS in rows and columns.
    # Ring-shaped 2D marginals expose joint geometry while both coordinate
    # axes retain equal second moments. Narrow radial noise makes the gain
    # visible without inventing a target MSE.
    angles=rng.integers(0,16,size=(64,4))*2*np.pi/16
    radius=np.sqrt(2)+rng.normal(0,.085,size=(64,4))
    half=np.stack([radius*np.cos(angles),radius*np.sin(angles)],axis=-1).reshape(64,8)
    p=np.r_[half,-half]
    for _ in range(40):
        p/=np.sqrt(np.mean(p*p,axis=0,keepdims=True))
        p/=np.sqrt(np.mean(p*p,axis=1,keepdims=True))
    scalar_cb=np.sort(kmeans2(p.reshape(-1,1),4,iter=100,minit='++',rng=rng)[0].ravel())
    scalar=nearest(p.reshape(-1,1),scalar_cb[:,None]).reshape(p.shape)
    cb=kmeans2(p.reshape(-1,2),16,iter=100,minit='++',rng=rng)[0]
    joint=nearest(p.reshape(-1,2),cb).reshape(p.shape)
    d.update(vq_block=p,vq_scalar=scalar,vq_joint=joint,vq_codebook=cb,vq_scalar_codebook=scalar_cb)
    np.savez_compressed(QA/'synthetic_data.npz',**d)
    m=json.loads((QA/'metrics.json').read_text())
    m['quant_mse']=[float(np.mean((d['x'][18000:]-nearest(d['x'][18000:],d['uniform']))**2)),
                    float(np.mean((d['y'][18000:]-nearest(d['y'][18000:],lm))**2)),
                    float(np.mean((d['y'][18000:]-nearest(d['y'][18000:],vq))**2))]
    m['shared_lloyd_max_levels']=levels.tolist()
    m['raw_abs_quartiles']={k:np.quantile(np.abs(d[k]),[.25,.5,.75]).tolist() for k in ['raw','xh','bal']}
    m['vq_coded_domain_mse']=[float(np.mean((scalar-p)**2)),float(np.mean((joint-p)**2))]
    m['vq_block_rms_range']=[float(np.sqrt(np.mean(p*p,1)).min()),float(np.sqrt(np.mean(p*p,1)).max())]
    (QA/'metrics.json').write_text(json.dumps(m,indent=2))
    return m

def scalar_lines(levels):
    thresholds=(levels[1:]+levels[:-1])/2
    return [np.array([[v,-7.4],[v,7.4]]) for v in thresholds]+[np.array([[-7.4,v],[7.4,v]]) for v in thresholds]

def quant_scene(name,d,m):
    stage=list(SPECS).index(name)+1
    titles=['Stage 1/3: uniform scalar INT2','Stage 2/3: Hadamard, then 1D Lloyd-Max','Stage 3/3: joint 2D vector quantization']
    sc=Scene(name,titles[stage-1],'16 codewords = 4 bits per 2D vector = 2 bits per coordinate, excluding metadata')
    ax=sc.axis([.055,.16,.57,.64]);ax.set_aspect('equal');ax.set(xlim=(-7.4,7.4),ylim=(-7.4,7.4))
    ax.set_xlabel('Coordinate 1',fontsize=16);ax.set_ylabel('Coordinate 2',fontsize=16)
    ax.grid(alpha=.10,color=GOLD)
    cloud=d['x'][18000:18320] if stage<3 else d['y'][18000:18320]
    ghost=sc.dyn(ax.scatter(cloud[:,0],cloud[:,1],s=20,c=WHITE,alpha=.25,zorder=2))
    dots=sc.dyn(ax.scatter(cloud[:,0],cloud[:,1],s=22,c=WHITE,alpha=.8,zorder=4))
    cells=sc.dyn(LineCollection([],colors=GOLD,linewidths=2,alpha=.95));ax.add_collection(cells)
    residual=sc.dyn(LineCollection([],colors=RED,linewidths=1,alpha=.65));ax.add_collection(residual)
    centers=sc.dyn(ax.scatter([],[],s=115,marker='X',color=GOLD,zorder=5))
    state=sc.txt(.65,.79,size=22,color=GOLD,weight='bold')
    sc.fig.text(.65,.63,'MSE on 6,000 held-out points',fontsize=16,color=MUTED)
    number=sc.txt(.65,.58,size=40,color=TEAL)
    summary=sc.txt(.65,.45,size=19)
    explanation=sc.txt(.65,.30,size=16,color=MUTED)
    sc.fig.text(.045,.065,'Synthetic data. Shared training / test split. The payload comparison excludes scales and codebook storage.',fontsize=13,color=MUTED)
    if stage==1:
        explanation.set_text('Four scalar levels on each axis.\nLow-density corner cells waste coverage.\nRed lines show reconstruction residuals.')
        def update(p):
            u=smooth((p-.12)/.65);c=d['uniform'];src=d['x'][18000:18320];q=nearest(src,c)
            levels=np.unique(c[:,0]);cells.set_segments(scalar_lines(levels));ghost.set_offsets(src);dots.set_offsets(src*(1-u)+q*u)
            centers.set_offsets(c);residual.set_segments(np.stack([src,q],1));residual.set_alpha(.7*u)
            number.set_text(f'{m["quant_mse"][0]:.3f}');state.set_text('Uniform INT2\nshared block range')
            summary.set_text('2² = 4 scalar indices: {0, 1, 2, 3}\n16 rectangular product cells')
    elif stage==2:
        explanation.set_text('The same non-uniform levels on X and Y.\nEach axis quantizes independently.\nThe cells remain rectangular.')
        start=np.unique(d['uniform'][:,0]);target=d['shared_lm_levels']
        # Uniform grid is fixed throughout Phase A. Both axes move together
        # only in Phase B. Orthogonal rotation retains the ellipse eigenvalues.
        def update(p):
            seconds=p*12;angle=smooth(seconds/4)*np.pi/4
            r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            src=d['x'][18000:18320]@r
            u=smooth((seconds-4.4)/4.2);levels=start*(1-u)+target*u;c=grid_code([levels,levels])
            snap=smooth((seconds-9)/2);q=nearest(src,c)
            cells.set_segments(scalar_lines(levels));centers.set_offsets(c);ghost.set_offsets(src);dots.set_offsets(src*(1-snap)+q*snap)
            residual.set_segments(np.stack([src,q],1));residual.set_alpha(.6*snap)
            number.set_text(f'{np.mean((d["y"][18000:]-nearest(d["y"][18000:],c))**2):.3f}' if seconds>=4 else '...')
            state.set_text('A   Hadamard rotation\nuniform grid held fixed' if seconds<4.4 else 'B   1D Lloyd-Max\nthresholds + centroids slide')
            var=np.var(d['x'][:18000]@r,axis=0)
            summary.set_text(f'Axis variances: {var[0]:.2f}, {var[1]:.2f}\nEqualizing diagonals preserves\nthe ellipse and its correlation')
        (QA/'lloyd_max_validation.json').write_text(json.dumps({'phase_A_seconds':[0,4], 'phase_B_seconds':[4.4,8.6],
            'identical_x_y_levels':target.tolist(),'axis_aligned_rectangular_partition':True,'rotation_preserves_eigenvalues':True},indent=2))
    else:
        explanation.set_text('Joint centroids use both coordinates.\nVoronoi cells follow the joint density.\nThis illustration uses Lloyd VQ.')
        def update(p):
            u=smooth((p-.10)/.55);snap=smooth((p-.65)/.25)
            src=d['y'][18000:18320];c=d['lm']*(1-u)+d['vq']*u;q=nearest(src,c)
            cells.set_segments(base.vor_edges(c));cells.set_color(TEAL);centers.set_offsets(c);centers.set_color(TEAL)
            dots.set_offsets(src*(1-snap)+q*snap);ghost.set_offsets(src)
            residual.set_segments(np.stack([src,q],1));residual.set_alpha(.75*snap)
            number.set_text(f'{np.mean((d["y"][18000:]-nearest(d["y"][18000:],c))**2):.3f}')
            state.set_text('Rectangular product cells\nbecome joint Voronoi cells')
            summary.set_text(f'{100*(1-m["quant_mse"][2]/m["quant_mse"][1]):.0f}% lower MSE than scalar Lloyd-Max\nSame 16 codewords')
    return sc.render(name,update)

def spectral_scene(name,d,m):
    h=hadamard(8)/np.sqrt(8);v=np.array([1.72,.28,1.3,.7,1.15,.85,1.05,.95])
    mh=np.sqrt(v[:,None]*v[None,:])*(.82*np.ones((8,8))+.18*np.eye(8));c=h@mh@h
    lam,u=np.linalg.eigh(c);order=np.argsort(lam)[::-1];lam=lam[order];u=u[:,order]
    if np.linalg.det(u)<0:u[:,-1]*=-1
    up,hp=orthogonal_path(u),orthogonal_path(h);error=np.diag([1]+[.15]*7)
    sc=Scene(name,'OSCAR: spectral importance before and after FWHT','Same query covariance on both sides. A: eigenbasis. B: simultaneous Hadamard mixing.')
    cmap=LinearSegmentedColormap.from_list('spectral_en',[TEAL,BG,GOLD]);norm=SymLogNorm(linthresh=.12,linscale=.65,vmin=-8,vmax=8)
    images=[];bars=[];labels=[];states=[];numbers=[];means=[]
    for j,color in enumerate([GOLD,TEAL]):
        x=.055+j*.495;states.append(sc.txt(x,.805,size=19,color=color,weight='bold'))
        a=sc.axis([x,.385,.405,.35]);a.set(xticks=range(8),yticks=range(8))
        images.append(sc.dyn(a.imshow(c,aspect='auto',cmap=cmap,norm=norm)))
        labels.append([sc.dyn(a.text(i,i,'',color=WHITE,ha='center',va='center',fontsize=13)) for i in range(8)])
        b=sc.axis([x,.185,.405,.14]);b.set(ylim=(0,1.05),xticks=[],yticks=[0,1]);b.set_ylabel('diag / shared max',fontsize=12)
        means.append(sc.dyn(b.axhline(1,color=MUTED,alpha=.6,lw=1)))
        bars.append([sc.dyn(p) for p in b.bar(range(8),np.diag(c),color=color)])
        numbers.append(sc.txt(x,.14,size=18,color=color))
    phase=sc.txt(.055,.355,size=15,color=MUTED)
    sc.fig.text(.045,.035,'Shared bar scale. Logit variance uses a synthetic frozen-error model. Equal importance diagonals do not imply whitening.',fontsize=12,color=MUTED)
    def update(p):
        sec=p*5.5
        if sec<=2.5:
            r=up(smooth(sec/2.5));mats=[c,r.T@c@r]
            states[0].set_text('Uncorrected covariance');states[1].set_text('OSCAR: query eigenbasis U')
            phase.set_text('A   Off-diagonal correlations disappear on the right')
        else:
            r=hp(smooth((sec-2.5)/3));mats=[r.T@c@r,r.T@np.diag(lam)@r]
            states[0].set_text('Hadamard only');states[1].set_text('OSCAR: U + Hadamard')
            phase.set_text('B   The same Hadamard path acts on both sides')
        maximum=max(np.diag(a).max() for a in mats)
        for j,a in enumerate(mats):
            images[j].set_data(a)
            for b,value in zip(bars[j],np.diag(a)):b.set_height(value/maximum)
            means[j].set_ydata([1/maximum]*2)
            for label,value in zip(labels[j],np.diag(a)):label.set_text(f'{value:.2f}')
            numbers[j].set_text(f'max/mean = {np.diag(a).max()/np.diag(a).mean():.2f}\nVar(Δlogits) = {np.trace(a@error)/8:.3f}')
        if p>=1-1e-10:phase.set_text('Final comparison, held for 2.5 seconds')
    return sc.render(name,update)

def temporal_scene(name,d,m):
    sc=Scene(name,'KVarN: raw magnitudes, token bursts and dual scaling','Same 128 × 32 block. Histograms use raw |x|, without division by token RMS.')
    h=hadamard(32)/np.sqrt(32);path=orthogonal_path(h)
    rms=lambda a:np.sqrt(np.mean(a*a,axis=1,keepdims=True))
    baseline=float(np.median(rms(d['raw'])))
    cmap=LinearSegmentedColormap.from_list('temporal_en',[BG,'#5c4720',GOLD,'#fff2d0'])
    bins=np.linspace(0,8,65);centers=(bins[:-1]+bins[1:])/2
    timelines=[];heat=[];hist=[];median=[];iqr=[];stats=[];scores=[]
    for j,color in enumerate([GOLD,TEAL]):
        x=.055+j*.495
        sc.fig.text(x,.795,'Hadamard only\nchannel mixing' if j==0 else 'Hadamard + Sinkhorn VarN\n128-token block',fontsize=18,color=color,weight='bold',va='top')
        a=sc.axis([x,.52,.40,.18]);a.set(xlim=(-1,128),ylim=(0,12),xticks=[0,64,127],yticks=[1,6,12]);a.axhline(1,color=MUTED,lw=1,alpha=.6)
        a.set_ylabel('Relative token RMS',fontsize=13)
        timelines.append([sc.dyn(b) for b in a.bar(np.arange(128),rms(d['raw']).ravel()/baseline,color=color,width=.9)])
        b=sc.axis([x,.37,.40,.09]);b.set(xticks=[],yticks=[])
        heat.append(sc.dyn(b.imshow(np.log1p(d['raw']**2),aspect='auto',cmap=cmap,vmin=0,vmax=7.5)))
        a=sc.axis([x,.14,.40,.17]);a.set(xlim=(0,8),ylim=(0,1.12),xticks=[0,2,4,6,8],yticks=[0,.5,1])
        a.set_title('Raw coordinate magnitude |x|',fontsize=13,color=MUTED,pad=8)
        a.set_xlabel('|x| in coded units',fontsize=11,labelpad=1)
        hist.append([sc.dyn(b) for b in a.bar(centers,np.zeros(64),width=.118,color=color,alpha=.7)])
        patch=Rectangle((0,0),1,1.12,facecolor=color,alpha=.14);a.add_patch(patch);iqr.append(sc.dyn(patch))
        median.append(sc.dyn(a.axvline(0,color=WHITE,lw=2.2)))
        stats.append(sc.txt(x+.225,.300,size=12.5,color=WHITE,
                            bbox={'facecolor':BG,'alpha':.88,'edgecolor':'none','pad':2}))
        scores.append(sc.txt(x,.077,size=18,color=color))
    status=sc.txt(.55,.485,size=14,color=MUTED)
    sc.fig.text(.055,.485,'Orthogonal mixing leaves token bursts intact',fontsize=13,color=MUTED,va='top')
    sc.fig.text(.045,.023,'White line: median |x|. Shading: IQR. Tail mass beyond 8 is reported. Inverse scales restore attention amplitudes.',fontsize=11,color=MUTED)
    history=[]
    def update(p):
        seconds=p*12
        if seconds<=4:
            r=path(smooth(seconds/4));left=d['raw']@r;right=left
            status.set_text('A   FWHT on BOTH halves')
            query=d['qa']@h.T@r;lv=float(np.var(query@(qblock(left)-left).T/np.sqrt(32)));rv=lv
        else:
            left=d['xh'];z=np.clip((seconds-4)/8,0,1)*8;k=min(int(z),7);u=smooth(z-k)
            a,b=d['states'][k:k+2];right=a*np.exp(u*np.log(np.abs(b/a).clip(1e-12)))
            status.set_text(f'B   VarN iteration {min(k+1,8)}/8')
            restored=qblock(right)*(d['xh']/right);rv=float(np.var(d['qa']@(restored-d['xh']).T/np.sqrt(32)))
            lv=m['temporal_score_error_variance'][0]
        assert np.allclose(rms(left),rms(d['raw']),atol=1e-9)
        quartiles=[]
        for j,a in enumerate([left,right]):
            unit=baseline if j==0 else float(np.median(rms(a)))
            profile=rms(a).ravel()/unit
            for bar,value in zip(timelines[j],profile):bar.set_height(value)
            heat[j].set_data(np.log1p(a*a))
            values=np.abs(a).ravel();q1,med,q3=np.quantile(values,[.25,.5,.75]);quartiles.append([q1,med,q3])
            counts=np.histogram(values,bins=bins)[0]/len(values)/np.diff(bins)
            for bar,value in zip(hist[j],counts):bar.set_height(value)
            median[j].set_xdata([med,med]);iqr[j].set_x(q1);iqr[j].set_width(q3-q1)
            stats[j].set_text(f'median {med:.2f}\nIQR [{q1:.2f}, {q3:.2f}]\n|x| > 8: {100*np.mean(values>8):.1f}%')
        scores[0].set_text(f'Var(Δscores) = {lv:.2f}');scores[1].set_text(f'Var(Δscores) = {rv:.2f}')
        if p>=1-1e-10:status.set_text('VarN 8/8, final hold 2.5 s')
        history.append({'seconds':seconds,'quartiles':np.array(quartiles).tolist(),'score_variance':[lv,rv]})
    out=sc.render(name,update)
    (QA/'temporal_en_validation.json').write_text(json.dumps({'raw_abs_quartiles':m['raw_abs_quartiles'],
        'token_norm_preservation_verified':True,'history':history,'top_chart_units':'token RMS / block median RMS'},indent=2))
    return out

def pipeline_precondition(name,d,m):
    sc=Scene(name,'Independent roles: OSCAR spectral, KVarN temporal','A separable 128 × 8 energy diagnostic makes both transitions visible on one fixed gamma scale')
    v=np.array([1.72,.28,1.3,.7,1.15,.85,1.05,.95]);temporal=np.ones(128)
    temporal[19:24]=8;temporal[67:73]=5;temporal[106:110]=7
    e0=temporal[:,None]*v;e1=temporal[:,None]*np.ones((1,8));e2=np.ones((128,8))
    sc.fig.text(.06,.815,'Tokens × spectral channels',color=MUTED,fontsize=16)
    a=sc.axis([.065,.255,.46,.50]);a.set(xlabel='Spectral channels',ylabel='Sequence position T = 128',xticks=range(8),yticks=[0,32,64,96,127])
    norm=PowerNorm(gamma=.65,vmin=0,vmax=13.76)
    im=sc.dyn(a.imshow(e0,aspect='auto',cmap='inferno',norm=norm))
    cax=sc.fig.add_axes([.55,.255,.018,.50]);cb=sc.fig.colorbar(im,cax=cax,ticks=[0,1,3,7,13.76]);cb.ax.tick_params(colors=MUTED,labelsize=12);cb.set_label('Relative diagnostic energy',color=MUTED,fontsize=13)
    state=sc.txt(.67,.78,size=23,color=GOLD,weight='bold');desc=sc.txt(.67,.64,size=18)
    spectral=sc.txt(.67,.45,size=24,color=TEAL);token=sc.txt(.67,.32,size=22,color=TEAL)
    steps=[sc.txt(.06,.15,'1  OSCAR: spectral importance',size=19),sc.txt(.56,.15,'2  KVarN: temporal range',size=19)]
    sc.fig.text(.045,.075,'Displayed energy = token envelope × channel importance. This diagnostic separates the two preconditioning roles.',fontsize=12,color=MUTED)
    sc.fig.text(.045,.038,'Composable primitives. Select one compatible rotation, preserve inverse scales, and verify ordering on real model activations.',fontsize=12,color=MUTED)
    def update(p):
        sec=p*12;stage=0 if sec<6 else 1;u=smooth(((sec if stage==0 else sec-6)-.4)/4.8)
        e=e0*(1-u)+e1*u if stage==0 else e1*(1-u)+e2*u
        im.set_data(e)
        ratio=float(e.mean(0).max()/e.mean());spread=float(e.mean(1).max()/e.mean(1).min())
        state.set_text('Stage 1   OSCAR' if stage==0 else 'Stage 2   KVarN')
        desc.set_text('Equalize spectral importance.\nVertical channel bands rebalance.\nTemporal bursts remain.' if stage==0 else 'Reduce temporal dynamic range.\nHorizontal burst bands fade.\nThe coded block becomes balanced.')
        spectral.set_text(f'Spectral max/mean\n{ratio:.2f}');token.set_text(f'Token max/min energy\n{spread:.2f}')
        for j,step in enumerate(steps):step.set_color(TEAL if j<=stage else MUTED)
    (QA/'pipeline_precondition_validation.json').write_text(json.dumps({'diagnostic':'outer product of token envelope and channel importance',
        'stage_0_spectral_ratio':1.72,'stage_1_spectral_ratio':1.0,'stage_1_token_energy_ratio':8.0,'stage_2_token_energy_ratio':1.0,
        'fixed_gamma':.65,'vmin':0,'vmax':13.76,'actual_reconstruction_error':False},indent=2))
    return sc.render(name,update)

def pipeline_vq(name,d,m):
    sc=Scene(name,'Stage 3: joint VQ on a balanced coded block','Dedicated residual scale. Compare scalar and joint codebooks at the same 2-bit payload per coordinate.')
    x=d['vq_block'];scalar=d['vq_scalar'];joint=d['vq_joint'];e0=(scalar-x)**2;e1=(joint-x)**2
    vmax=float(max(e0.max(),e1.max()))
    a=sc.axis([.065,.27,.46,.49]);a.set(xlabel='Coded channels, paired for VQ',ylabel='Tokens T = 128',xticks=range(8),yticks=[0,32,64,96,127])
    norm=PowerNorm(gamma=.6,vmin=0,vmax=vmax)
    im=sc.dyn(a.imshow(e0,aspect='auto',cmap='inferno',norm=norm))
    cax=sc.fig.add_axes([.55,.27,.018,.49]);cb=sc.fig.colorbar(im,cax=cax);cb.ax.tick_params(colors=MUTED,labelsize=12);cb.set_label('Squared reconstruction residual',color=MUTED,fontsize=13)
    state=sc.txt(.67,.79,size=22,color=GOLD,weight='bold');desc=sc.txt(.67,.65,size=18)
    value=sc.txt(.67,.48,size=35,color=TEAL);gain=sc.txt(.67,.34,size=19)
    pair=sc.axis([.68,.125,.23,.15]);pair.set(xticks=[],yticks=[],xlim=(-2.3,2.3),ylim=(-2.3,2.3));pair.set_title('16 joint 2D codewords',color=MUTED,fontsize=13)
    pair.scatter(d['vq_codebook'][:,0],d['vq_codebook'][:,1],s=38,c=TEAL,marker='X')
    sc.fig.text(.045,.15,'Codebook: 16 vectors in 2D, compared with a 4 × 4 scalar product codebook',fontsize=13,color=MUTED)
    sc.fig.text(.045,.074,'The heatmap shows measured coded-domain residual energy. One fixed scale covers the entire VQ transition.',fontsize=12,color=MUTED)
    sc.fig.text(.045,.038,'Synthetic unit-RMS tile. Metadata excluded. End-to-end attention gains require inverse scales and a model ablation.',fontsize=12,color=MUTED)
    def update(p):
        u=smooth((p-.15)/.70)
        # Stagger discrete codeword assignment by token. Every displayed row
        # is a real scalar or VQ residual, rather than a fabricated loss blend.
        count=int(round(u*128));e=e0.copy();e[:count]=e1[:count]
        im.set_data(e);state.set_text('Scalar product codebook' if count==0 else f'Joint VQ: {count}/128 tokens')
        desc.set_text('Select each 2D codeword jointly.\nThe residual energy falls as\ntokens switch to joint coding.')
        value.set_text(f'MSE  {e.mean():.3f}');gain.set_text(f'{e0.mean():.3f} to {e1.mean():.3f}, {100*(1-e1.mean()/e0.mean()):.1f}% lower')
    (QA/'pipeline_vq_validation.json').write_text(json.dumps({'scalar_mse':float(e0.mean()),'joint_vq_mse':float(e1.mean()),
        'fixed_scale':[0,vmax],'gamma':.6,'actual_residuals':True,'row_rms':[float(np.sqrt(np.mean(x*x,1)).min()),float(np.sqrt(np.mean(x*x,1)).max())]},indent=2))
    return sc.render(name,update)

def render_one(name):
    with np.load(QA/'synthetic_data.npz') as f:d={k:f[k] for k in f.files}
    m=json.loads((QA/'metrics.json').read_text())
    if name.startswith('quant_'):return quant_scene(name,d,m)
    if name.startswith('oscar_'):return spectral_scene(name,d,m)
    if name.startswith('kvarn_'):return temporal_scene(name,d,m)
    if name=='pipeline_step1_2_oscar_kvarn':return pipeline_precondition(name,d,m)
    return pipeline_vq(name,d,m)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--all',action='store_true');ap.add_argument('--prepare',action='store_true');ap.add_argument('--name',choices=list(SPECS));a=ap.parse_args()
    if a.prepare or not (QA/'synthetic_data.npz').exists():prepare()
    if a.all:
        with ProcessPoolExecutor(max_workers=3) as ex:report=list(ex.map(render_one,SPECS))
        (QA/'media_manifest.json').write_text(json.dumps(report,indent=2))
    elif a.name:render_one(a.name)
