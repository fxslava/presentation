"""Six deterministic, one-shot 1080p animations for the 14-slide review.

Every renderer ends at progress=1 and appends exactly 50 static frames
(2.5 seconds at 20 fps). There is no reverse/reset branch. The exported
poster is also the final state, so media fallback never reveals an old state.
Synthetic metrics are computed, not hand-authored. Codebooks/scales are
explicitly excluded from the equal-payload-rate illustration.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.linalg import hadamard
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Voronoi
import deck_style as ds

ROOT=Path(__file__).resolve().parent
QA=ROOT/'review_build'/'v2';QA.mkdir(parents=True,exist_ok=True)
BG='#0D0D0D';GOLD='#D4AF37';TEAL='#2DD4BF';WHITE='#EFEFEA';MUTED='#ABAFAF';RED='#F08068'
FPS=20;HOLD=50
SPECS={
 'quant_stage1_uniform':8,
 'quant_stage2_lloydmax':10,
 'quant_stage3_vq_packing':10,
 'oscar_spectral_vs_hadamard':12,
 'kvarn_temporal_scores':12,
 'pipeline_oscar_kvarn_vq':15,
}

def smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)
def nearest(x,c):
    return c[((x[:,None,:]-c[None,:,:])**2).sum(2).argmin(1)]
def grid_code(levels):return np.array([(a,b) for a in levels[0] for b in levels[1]])
def qblock(x):
    lo,hi=x.min(),x.max();step=max((hi-lo)/3,1e-8)
    return np.round(np.clip((x-lo)/step,0,3))*step+lo
def balance(x,steps=8):
    y=x.copy();sr=np.ones((len(x),1));sc=np.ones((1,x.shape[1]));states=[y.copy()]
    for _ in range(steps):
        a=np.std(y,axis=0,keepdims=True).clip(1e-5);y/=a;sc*=a
        b=np.std(y,axis=1,keepdims=True).clip(1e-5);y/=b;sr*=b
        states.append(y.copy())
    return y,sr,sc,np.array(states)

def prepare():
    rng=np.random.default_rng(20261130)
    x=rng.normal(size=(24000,2))
    x[:,1]=.12*x[:,0]+np.sqrt(1-.12**2)*x[:,1]
    x*=np.array([2.2,.38]);x[:240]*=2.5
    # A normalized FWHT followed by a harmless sign flip is a proper 2D
    # rotation, allowing a norm-preserving continuous visual interpolation.
    H2=np.array([[1,-1],[1,1]])/np.sqrt(2);y=x@H2
    train,test=18000,slice(18000,None)
    # A shared block range leaves genuinely empty corner cells on raw,
    # anisotropic activations, as in a scalar quantizer with one block scale.
    scale=float(np.sqrt(np.mean(np.var(x[:train],axis=0))))
    uniform=grid_code([np.array([-3,-1,1,3])*scale for j in range(2)])
    levels=[np.sort(kmeans2(y[:train,j,None],4,iter=40,minit='++',rng=rng)[0].ravel()) for j in range(2)]
    lm=grid_code(levels)
    vq=kmeans2(y[:train],16,iter=60,minit='++',rng=rng)[0]
    ii,jj=linear_sum_assignment(((lm[:,None]-vq[None])**2).sum(2));vq=vq[jj]
    mses=[float(np.mean((x[test]-nearest(x[test],uniform))**2)),
          float(np.mean((y[test]-nearest(y[test],lm))**2)),
          float(np.mean((y[test]-nearest(y[test],vq))**2))]
    d=8;H=hadamard(d)/np.sqrt(d)
    diag=np.array([1.72,.28,1.3,.7,1.15,.85,1.05,.95])
    off=rng.normal(0,.035,size=(d,d));off=(off+off.T)/2;np.fill_diagonal(off,0)
    for a,b in [(0,1),(2,3),(4,5),(6,7)]:off[a,b]=off[b,a]=.25
    mh=np.diag(diag)+off;C=H@mh@H
    eig,U=np.linalg.eigh(C);order=np.argsort(eig)[::-1];eig=eig[order];U=U[:,order]
    R=U@H;mr=R.T@C@R
    # The frozen-error model in OSCAR's analysis: identical E in coded axes.
    E=np.diag([1]+[.15]*7)
    modelvars=[float(np.trace(mh@E)/d),float(np.trace(mr@E)/d)]
    # Exact correlated query sample Q'Q/N = C, shared on both sides.
    q0=np.linalg.qr(rng.normal(size=(256,d)))[0]*np.sqrt(256)
    Q=q0@np.linalg.cholesky(C).T
    T=128;D=32;H32=hadamard(D)/np.sqrt(D)
    raw=rng.normal(size=(T,D))*np.geomspace(.25,3,D)
    bursts=np.ones(T);bursts[19:24]=7;bursts[67:73]=5;bursts[106:110]=8
    raw*=bursts[:,None]
    xh=raw@H32;bal,sr,sc,states=balance(xh)
    qa=rng.normal(size=(64,D))
    err0=qblock(xh)-xh;err1=qblock(bal)*sr*sc-xh
    scorevars=[float(np.var(qa@err0.T/np.sqrt(D))),float(np.var(qa@err1.T/np.sqrt(D)))]
    # Pipeline uses the same spectral metric and a T x 8 cache tile.
    p_raw=raw[:,:8]*np.array([1,.5,2,.4,1.5,.7,1.1,.6])
    p_rot=p_raw@R;p_bal,p_sr,p_sc,p_states=balance(p_rot)
    pairs=p_bal.reshape(-1,2)
    cb=kmeans2(pairs,16,iter=50,minit='++',rng=rng)[0]
    pvq=nearest(pairs,cb).reshape(p_bal.shape)
    recs=[qblock(p_raw),qblock(p_rot)@R.T,
          (qblock(p_bal)*p_sr*p_sc)@R.T,(pvq*p_sr*p_sc)@R.T]
    p_mse=[float(np.mean((p_raw-a)**2)/np.mean(p_raw**2)) for a in recs]
    data={'x':x,'y':y,'uniform':uniform,'lm':lm,'vq':vq,'H2':H2,
          'C':C,'mh':mh,'U':U,'eig':eig,'R':R,'mr':mr,'Q':Q,
          'raw':raw,'xh':xh,'bal':bal,'states':states,'sr':sr,'sc':sc,
          'p_raw':p_raw,'p_rot':p_rot,'p_bal':p_bal,'p_states':p_states,'pvq':pvq}
    np.savez_compressed(QA/'synthetic_data.npz',**data)
    metrics={'seed':20261130,'quant_mse':mses,'test_points':6000,'training_points':18000,
             'payload_bits_per_coordinate':2,'codebook_centroids':16,
             'rotated_axis_variance':np.var(y,axis=0).tolist(),
             'spectral_diag_max_mean':[float(np.diag(mh).max()/np.diag(mh).mean()),float(np.diag(mr).max()/np.diag(mr).mean())],
             'spectral_frozen_error_variance':modelvars,'temporal_score_error_variance':scorevars,
             'pipeline_relative_reconstruction_mse':p_mse,
             'notice':'Synthetic illustration. Codebook and scale storage excluded from 2-bit payload comparison. Frozen-error spectral variance is a surrogate, not a universal guarantee.'}
    (QA/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print(json.dumps(metrics,indent=2),flush=True)
    return metrics

class Scene:
    def __init__(self,title,subtitle=''):
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'text.color':WHITE,
                             'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED})
        self.fig=plt.figure(figsize=ds.FIGSIZE_16_9,dpi=ds.DPI_16_9,facecolor=BG)
        self.fig.text(.045,.94,title,color=GOLD,fontsize=25,weight='bold')
        if subtitle:self.fig.text(.045,.885,subtitle,color=MUTED,fontsize=16)
        self.art=[]
    def dyn(self,a):
        a.set_animated(True);self.art.append(a);return a
    def txt(self,x,y,s='',size=18,color=WHITE,**kw):
        return self.dyn(self.fig.text(x,y,s,fontsize=size,color=color,va='top',**kw))
    def axis(self,rect):
        a=self.fig.add_axes(rect,facecolor=BG)
        for sp in a.spines.values():sp.set_color('#494535')
        a.tick_params(labelsize=13)
        return a
    def render(self,name,update):
        motion=int(SPECS[name]*FPS);frames=motion+HOLD
        self.fig.canvas.draw();background=self.fig.canvas.copy_from_bbox(self.fig.bbox)
        cmd=[ds.ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','rgba','-s','1920x1080','-r',str(FPS),'-i','-',
             '-an','-c:v','libx264','-crf',str(ds.H264_CRF),'-preset',ds.H264_PRESET,'-threads','2',
             '-pix_fmt','yuv420p','-profile:v','high','-movflags','+faststart',str(ROOT/(name+'.mp4'))]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
        final=None
        try:
            for frame in range(motion):
                update(frame/(motion-1))
                self.fig.canvas.restore_region(background)
                renderer=self.fig.canvas.get_renderer()
                for a in self.art:a.draw(renderer)
                rgba=np.asarray(self.fig.canvas.buffer_rgba()).copy()
                final=rgba.tobytes();proc.stdin.write(final)
                if frame in [0,motion//3,2*motion//3,motion-1]:
                    Image.fromarray(rgba[:,:,:3]).resize((1280,720)).save(QA/f'{name}_{frame:03}.png')
                if frame%80==0:print(f'{name}: {frame}/{frames}',flush=True)
            for _ in range(HOLD):proc.stdin.write(final)
            proc.stdin.close();error=proc.stderr.read().decode();code=proc.wait()
            if code:raise RuntimeError(error)
        finally:
            if proc.poll() is None:proc.kill()
        Image.fromarray(rgba[:,:,:3]).save(ROOT/(name+'_poster.png'))
        path=ROOT/(name+'.mp4')
        info={'name':name,'width':1920,'height':1080,'fps':FPS,'motion_frames':motion,'hold_frames':HOLD,
              'frames':frames,'duration_s':frames/FPS,'hold_seconds':2.5,'play_count':1,
              'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        (QA/(name+'.json')).write_text(json.dumps(info,indent=2))
        plt.close(self.fig)
        print(f'FINISHED {name}: {frames} frames, final hold 2.5 s',flush=True)
        return info

def vor_edges(c):
    v=Voronoi(c);out=[];middle=c.mean(0)
    for ij,inds in zip(v.ridge_points,v.ridge_vertices):
        if -1 not in inds:out.append(v.vertices[inds])
        else:
            p=v.vertices[[i for i in inds if i>=0][0]]
            t=c[ij[1]]-c[ij[0]];t/=np.linalg.norm(t)
            n=np.array([-t[1],t[0]]);n*=np.sign(np.dot(c[ij].mean(0)-middle,n))
            out.append(np.array([p,p+n*40]))
    return out

def quant_scene(name,data,metrics):
    stage=list(SPECS).index(name)+1
    title=['1 / 3   Равномерная сетка INT2','2 / 3   FWHT + скалярный Lloyd–Max','3 / 3   Совместный 2D-кодбук VQ'][stage-1]
    sc=Scene(title,'Одна выборка. 16 центроидов = 4 бита / 2D-вектор = 2 бита / координату')
    ax=sc.axis([.055,.16,.57,.64]);ax.set_aspect('equal');ax.set(xlim=(-7.4,7.4),ylim=(-7.4,7.4))
    ax.set_xlabel('Координата 1',fontsize=16);ax.set_ylabel('Координата 2',fontsize=16)
    ax.grid(alpha=.13,color=GOLD)
    cloud=data['x'][18000:18320] if stage<3 else data['y'][18000:18320]
    ghost=sc.dyn(ax.scatter(cloud[:,0],cloud[:,1],s=20,c=WHITE,alpha=.2,zorder=2))
    dots=sc.dyn(ax.scatter(cloud[:,0],cloud[:,1],s=22,c=WHITE,alpha=.8,zorder=4))
    initial=data['uniform'] if stage==1 else (data['uniform']@data['H2'] if stage==2 else data['lm'])
    cells=sc.dyn(LineCollection([],colors=GOLD,linewidths=1.8,alpha=.85));ax.add_collection(cells)
    residual=sc.dyn(LineCollection([],colors=RED,linewidths=1,alpha=.65));ax.add_collection(residual)
    centers=sc.dyn(ax.scatter(initial[:,0],initial[:,1],s=115,marker='X',color=GOLD,zorder=5))
    # Visible empty corners are low-density regions, not a separate bit budget.
    for xx,yy in [(-7,-7),(3.5,-7),(-7,3.5),(3.5,3.5)]:
        patch=Rectangle((xx,yy),3.5,3.5,facecolor=RED,alpha=.065,edgecolor='none');ax.add_patch(patch)
    state=sc.txt(.66,.78,size=20,color=GOLD)
    sc.fig.text(.66,.62,'MSE на 6000 новых точках',fontsize=16,color=MUTED)
    number=sc.txt(.66,.57,size=42,color=TEAL)
    summary=sc.txt(.66,.43,size=18)
    explanation=sc.txt(.66,.28,size=17,color=MUTED)
    sc.fig.text(.045,.065,'Синтетические KV-активации. Бюджет относится к индексам, без шкал и хранения кодбука.',fontsize=13,color=MUTED)
    if stage==1:
        explanation.set_text('Четыре уровня на каждую ось.\nДалёкие угловые узлы почти пусты.\nОстатки показаны красным.')
        def update(p):
            u=smooth((p-.12)/.65);c=data['uniform'];src=data['x'][18000:18320];q=nearest(src,c)
            cells.set_segments(vor_edges(c));ghost.set_offsets(src);dots.set_offsets(src*(1-u)+q*u)
            centers.set_offsets(c);residual.set_segments(np.stack([src,q],1));residual.set_alpha(.7*u)
            number.set_text(f'{metrics["quant_mse"][0]:.3f}')
            state.set_text('Uniform INT2\nобщий диапазон блока ±3σ')
            summary.set_text('Прямоугольные ячейки\nне учитывают совместную плотность.')
    elif stage==2:
        explanation.set_text('Центроиды учатся отдельно по осям.\nПосле FWHT дисперсии сближаются.\nКорреляция между осями остаётся.')
        start=grid_code([np.array([-3,-1,1,3])*np.std(data['y'][:18000,j]) for j in range(2)])
        def update(p):
            rot=smooth(p/.38);theta=rot*np.pi/4;R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            src=data['x'][18000:18320]@R
            v=smooth((p-.40)/.30);c=start*(1-v)+data['lm']*v
            snap=smooth((p-.68)/.25);q=nearest(src,c)
            cells.set_segments(vor_edges(c));centers.set_offsets(c);ghost.set_offsets(src);dots.set_offsets(src*(1-snap)+q*snap)
            residual.set_segments(np.stack([src,q],1));residual.set_alpha(.6*snap)
            number.set_text(f'{metrics["quant_mse"][1]:.3f}')
            state.set_text('FWHT: смешивание каналов' if p<.4 else '1D Lloyd–Max\nнеравномерные интервалы')
            summary.set_text(f'−{100*(1-metrics["quant_mse"][1]/metrics["quant_mse"][0]):.0f}% к uniform INT2\nЯчейки всё ещё прямоугольные.')
    else:
        explanation.set_text('Центроиды используют совместную\nгеометрию и корреляцию координат.\nЭто Lloyd VQ, не реализация E₈.')
        def update(p):
            morph=smooth((p-.10)/.55);snap=smooth((p-.57)/.28)
            src=data['y'][18000:18320];c=data['lm']*(1-morph)+data['vq']*morph;q=nearest(src,c)
            cells.set_segments(vor_edges(c));cells.set_color(TEAL);centers.set_offsets(c);centers.set_color(TEAL)
            dots.set_offsets(src*(1-snap)+q*snap);ghost.set_offsets(src)
            residual.set_segments(np.stack([src,q],1));residual.set_alpha(.75*snap)
            number.set_text(f'{metrics["quant_mse"][2]:.3f}')
            state.set_text('Прямоугольники превращаются\nв совместные ячейки Вороного')
            summary.set_text(f'−{100*(1-metrics["quant_mse"][2]/metrics["quant_mse"][1]):.0f}% к 1D Lloyd–Max\nТе же 16 центроидов.')
    return sc.render(name,update)

def spectral_scene(name,data,metrics):
    sc=Scene('OSCAR: сначала собственный базис, затем Hadamard','Одинаковые запросы Q и frozen-error модель остатка E. d = 8, синтетическая иллюстрация.')
    axs=[sc.axis([.06,.37,.38,.38]),sc.axis([.56,.37,.38,.38])]
    cmap=LinearSegmentedColormap.from_list('cov',['#2b675e',BG,GOLD])
    ims=[];profiles=[];diagonal_labels=[]
    for j,ax in enumerate(axs):
        ims.append(sc.dyn(ax.imshow(data['mh'] if j==0 else data['C'],cmap=cmap,vmin=-1.8,vmax=1.8,aspect='auto')))
        ax.set_xticks(range(8));ax.set_yticks(range(8));ax.tick_params(labelsize=12)
        diagonal_labels.append([sc.dyn(ax.text(i,i,'',ha='center',va='center',fontsize=13,color=WHITE)) for i in range(8)])
        b=sc.axis([.06+j*.5,.19,.38,.12]);b.set(ylim=(0,2),xticks=[],yticks=[1,2]);b.axhline(1,color=MUTED,lw=1)
        profiles.append([sc.dyn(a) for a in b.bar(range(8),np.ones(8),color=GOLD if j==0 else TEAL)])
    sc.fig.text(.06,.80,'Только Hadamard',fontsize=21,color=GOLD,weight='bold')
    right=sc.txt(.56,.80,'',size=21,color=TEAL,weight='bold')
    leftm=sc.txt(.06,.14,'',size=19,color=GOLD);rightm=sc.txt(.56,.14,'',size=19,color=TEAL)
    sc.fig.text(.045,.045,'1.72 / 1.00 соответствуют метрике табл. 10. Var(Δлогитов) ниже: синтетическая frozen-error модель.',fontsize=12,color=MUTED)
    def update(p):
        mh=data['mh'];eig=np.diag(data['eig']);mr=data['mr']
        if p<.55:
            u=smooth(p/.30);mat=data['C']*(1-u)+eig*u
            label=r'$U_Q$: на диагонали остаются λ₁…λ₈'
        else:
            u=smooth((p-.55)/.33);mat=eig*(1-u)+mr*u;label=r'$U_Q + H$: диагональ равномерна'
        ims[0].set_data(mh);ims[1].set_data(mat)
        for labels,vals in zip(diagonal_labels,[np.diag(mh),np.diag(mat)]):
            for label_artist,val in zip(labels,vals):label_artist.set_text(f'{val:.2f}')
        for bars,vals in zip(profiles,[np.diag(mh),np.diag(mat)]):
            for b,v in zip(bars,vals):b.set_height(v)
        ratio=np.diag(mat).max()/np.diag(mat).mean()
        right.set_text(label)
        leftm.set_text(f'max/mean = 1.72\nVar(Δлогитов) = {metrics["spectral_frozen_error_variance"][0]:.3f}')
        currentvar=float(np.trace(mat@np.diag([1]+[.15]*7))/8)
        rightm.set_text(f'max/mean = {ratio:.2f}\nVar(Δлогитов) = {currentvar:.3f}')
    return sc.render(name,update)

def temporal_scene(name,data,metrics):
    sc=Scene('KVarN: временные всплески в блоке из 128 токенов','FWHT смешивает каналы. Нормы отдельных токенов при этом сохраняются.')
    sc.fig.text(.055,.79,'Только Hadamard\nпо каналам',fontsize=20,color=GOLD,weight='bold')
    sc.fig.text(.55,.79,'Hadamard + Sinkhorn VarN\nблок из 128 токенов',fontsize=20,color=TEAL,weight='bold')
    xs=np.arange(128);rms=lambda x:np.sqrt(np.mean(x*x,axis=1))
    rawr=rms(data['xh']);base=np.median(rawr);rawr/=base
    bars=[];heat=[]
    cmap=LinearSegmentedColormap.from_list('energy',[BG,'#5c4720',GOLD,'#f6ecc8'])
    for j in range(2):
        a=sc.axis([.055+j*.495,.48,.40,.24]);a.set(xlim=(-1,128),ylim=(0,12),yticks=[1,6,12],xticks=[0,64,127])
        a.axhline(1,color=MUTED,lw=1);a.set_ylabel('RMS / исходная медиана',fontsize=13)
        bars.append([sc.dyn(b) for b in a.bar(xs,rawr,color=GOLD if j==0 else TEAL,width=.9)])
        b=sc.axis([.055+j*.495,.21,.40,.17]);b.set(xticks=[],yticks=[])
        heat.append(sc.dyn(b.imshow(np.log1p(data['xh']**2),aspect='auto',cmap=cmap,vmin=0,vmax=5)))
    l=sc.txt(.055,.15,size=20,color=GOLD);r=sc.txt(.55,.15,size=20,color=TEAL)
    status=sc.txt(.55,.43,size=16,color=MUTED)
    # Pair the sixteen -1 eigenvectors of H32. Rotating each pair through pi
    # produces a real orthogonal path I -> H, preserving all token norms.
    wh=hadamard(32)/np.sqrt(32);ev,vec=np.linalg.eigh(wh);negative=np.where(ev<0)[0]
    def rotated_cache(u):
        turn=np.eye(32);co,si=np.cos(np.pi*u),np.sin(np.pi*u)
        for a,b in zip(negative[::2],negative[1::2]):
            turn[a,a]=turn[b,b]=co;turn[a,b]=-si;turn[b,a]=si
        return data['raw']@(vec@turn@vec.T)
    sc.fig.text(.045,.045,'Сравнивается Var ошибки скоров после INT2 + восстановления шкал. Истинные attention-скоры не сглаживаются.',fontsize=12,color=MUTED)
    def update(p):
        z=smooth((p-.2)/.65)*(len(data['states'])-1);idx=min(int(z),len(data['states'])-2);u=z-idx
        y=data['states'][idx]*(1-u)+data['states'][idx+1]*u
        before=rotated_cache(smooth(p/.18))
        if p<.20:y=before
        normalized=rms(y);normalized/=np.median(normalized)
        for b,v in zip(bars[1],normalized):b.set_height(v)
        heat[0].set_data(np.log1p(before**2));heat[1].set_data(np.log1p(y**2))
        status.set_text('FWHT по каналам: нормы сохраняются' if p<.20 else f'Итерация VarN: {min(idx+1,8)} / 8')
        l.set_text(f'Var(Δскоров) = {metrics["temporal_score_error_variance"][0]:.2f}')
        val=metrics['temporal_score_error_variance'][0]*(1-smooth((p-.2)/.65))+metrics['temporal_score_error_variance'][1]*smooth((p-.2)/.65)
        r.set_text(f'Var(Δскоров) = {val:.2f}')
    return sc.render(name,update)

def pipeline_scene(name,data,metrics):
    sc=Scene('OSCAR + KVarN + VQ: последовательная композиция','Иллюстрация на T × d блоке. Эффекты и выигрыш связки требуют совместной абляции.')
    ax=sc.axis([.055,.29,.59,.48]);ax.set(xlabel='Каналы d = 8',ylabel='Токены T = 128',xticks=range(8),yticks=[0,32,64,96,127])
    cmap=LinearSegmentedColormap.from_list('pipeline',[BG,'#284e48',TEAL,GOLD])
    image=sc.dyn(ax.imshow(np.log1p(data['p_raw']**2),aspect='auto',cmap=cmap,vmin=0,vmax=5))
    state=sc.txt(.68,.77,size=23,color=GOLD,weight='bold')
    obj=sc.txt(.68,.62,size=18)
    met=sc.txt(.68,.43,size=22,color=TEAL)
    steps=[]
    for i,label in enumerate(['1   OSCAR: спектр','2   KVarN: токены','3   VQ: кодбук']):
        steps.append(sc.txt(.055+i*.30,.18,label,size=18,color=MUTED))
    sc.fig.text(.045,.075,'Выравнивание важности и дисперсий не гарантирует гауссовость. FWHT не дублируется между этапами.',fontsize=13,color=MUTED)
    sc.fig.text(.045,.04,'MSE: относительная ошибка восстановленного синтетического блока. 2 бита/координату без метаданных.',fontsize=12,color=MUTED)
    arrays=[data['p_raw'],data['p_rot'],data['p_bal'],data['pvq']]
    titles=['1 / 3   OSCAR','2 / 3   KVarN','3 / 3   VQ']
    objects=['Выравнивает диагональ\nattention-метрики.\nВременные пики остаются.',
             'Нормализует блок по двум осям.\nАмплитуды хранятся в шкалах.\nТокены не смешиваются.',
             'Совместный 2D-кодбук.\n16 центроидов\nна пару каналов.\nМинимум MSE в этом примере.']
    def update(p):
        z=min(p*3,2.999999);stage=int(z);u=smooth((z-stage-.10)/.70)
        a=arrays[stage]*(1-u)+arrays[stage+1]*u
        image.set_data(np.log1p(a*a));state.set_text(titles[stage]);obj.set_text(objects[stage])
        vals=metrics['pipeline_relative_reconstruction_mse']
        mse=vals[stage]*(1-u)+vals[stage+1]*u
        if stage==0:
            start=np.diag(data['C']).max()/np.diag(data['C']).mean()
            finish=np.diag(data['mr']).max()/np.diag(data['mr']).mean()
            met.set_text(f'Важность: max/mean\n{start*(1-u)+finish*u:.2f}')
        elif stage==1:
            norms=np.std(data['p_rot'],axis=1);spread=norms.max()/np.median(norms)
            after=np.std(data['p_bal'],axis=1);finish=after.max()/np.median(after)
            met.set_text(f'σ токенов: max/median\n{spread*(1-u)+finish*u:.2f}')
        else:met.set_text(f'MSE восстановления\n{mse:.3f}')
        for i,t in enumerate(steps):t.set_color(TEAL if i<=stage else MUTED)
    return sc.render(name,update)

def render_one(name):
    with np.load(QA/'synthetic_data.npz') as f:data={k:f[k] for k in f.files}
    metrics=json.loads((QA/'metrics.json').read_text())
    if name.startswith('quant_'):return quant_scene(name,data,metrics)
    if name.startswith('oscar_'):return spectral_scene(name,data,metrics)
    if name.startswith('kvarn_'):return temporal_scene(name,data,metrics)
    return pipeline_scene(name,data,metrics)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--all',action='store_true');ap.add_argument('--name',choices=list(SPECS));ap.add_argument('--prepare',action='store_true');args=ap.parse_args()
    if args.prepare or not (QA/'synthetic_data.npz').exists():prepare()
    if args.all:
        with ProcessPoolExecutor(max_workers=3) as ex:results=list(ex.map(render_one,list(SPECS)))
        (QA/'media_manifest.json').write_text(json.dumps(results,indent=2))
    elif args.name:render_one(args.name)
if __name__=='__main__':main()
