"""Targeted v3 scenes: orthogonal spectral paths, live distributions, log error."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm, LogNorm
from matplotlib.patches import Rectangle
from scipy.linalg import hadamard,schur
from review_animations import Scene,smooth,balance,qblock,QA,GOLD,TEAL,WHITE,MUTED,BG

def orthogonal_path(matrix):
    """Return a real, continuous SO(n) path I -> matrix via real Schur blocks."""
    n=len(matrix)
    assert np.allclose(matrix.T@matrix,np.eye(n),atol=1e-9)
    assert np.linalg.det(matrix)>0
    t,z=schur(matrix,output='real');blocks=[];negative=[];i=0
    while i<n:
        if i+1<n and abs(t[i+1,i])>1e-8:
            blocks.append((i,i+1,float(np.arctan2(t[i+1,i],t[i,i]))));i+=2
        else:
            if t[i,i]<0:negative.append(i)
            i+=1
    assert len(negative)%2==0
    blocks.extend((a,b,np.pi) for a,b in zip(negative[::2],negative[1::2]))
    def at(u):
        out=np.eye(n)
        for a,b,angle in blocks:
            co,si=np.cos(angle*u),np.sin(angle*u)
            out[a,a]=out[b,b]=co;out[a,b]=-si;out[b,a]=si
        return z@out@z.T
    assert np.allclose(at(0),np.eye(n),atol=1e-9)
    assert np.allclose(at(1),matrix,atol=1e-9)
    for u in [.17,.43,.71]:assert np.allclose(at(u).T@at(u),np.eye(n),atol=1e-9)
    return at

def spectral_scene(name,data,metrics):
    h=hadamard(8)/np.sqrt(8)
    v=np.array([1.72,.28,1.3,.7,1.15,.85,1.05,.95])
    # Coherent correlations make the raw basis visibly anisotropic while
    # preserving the requested final Hadamard diagonal and error metrics.
    mh=np.sqrt(v[:,None]*v[None,:])*(.82*np.ones((8,8))+.18*np.eye(8))
    c=h@mh@h
    lam,u=np.linalg.eigh(c);idx=np.argsort(lam)[::-1];lam=lam[idx];u=u[:,idx]
    if np.linalg.det(u)<0:u[:,-1]*=-1
    to_u=orthogonal_path(u);to_h=orthogonal_path(h);diagonal=np.diag(lam)
    final=[h.T@c@h,h.T@diagonal@h]
    error=np.diag([1]+[.15]*7)
    assert np.allclose(final[0],mh,atol=1e-9)
    assert np.allclose(np.diag(final[1]),np.ones(8),atol=1e-9)
    assert np.allclose([np.trace(a@error)/8 for a in final],[.33275,.25625])
    sc=Scene('OSCAR: Hadamard на обеих половинах','Один исходный C_Q. Фаза A: собственный базис. Фаза B: синхронный FWHT. d = 8.')
    cmap=LinearSegmentedColormap.from_list('spectral_v3',[TEAL,BG,GOLD])
    norm=SymLogNorm(linthresh=.12,linscale=.65,vmin=-8,vmax=8)
    images=[];bars=[];labels=[];states=[];numbers=[];means=[]
    for j,color in enumerate([GOLD,TEAL]):
        x=.055+j*.495
        states.append(sc.txt(x,.805,size=19,color=color,weight='bold'))
        a=sc.axis([x,.385,.405,.35]);a.set(xticks=range(8),yticks=range(8))
        images.append(sc.dyn(a.imshow(c,aspect='auto',cmap=cmap,norm=norm)))
        labels.append([sc.dyn(a.text(i,i,'',color=WHITE,ha='center',va='center',fontsize=13)) for i in range(8)])
        b=sc.axis([x,.185,.405,.14]);b.set(ylim=(0,1.05),xticks=[],yticks=[0,1])
        b.set_ylabel('diag / общий max',fontsize=12)
        means.append(sc.dyn(b.axhline(1,color=MUTED,alpha=.6,lw=1)))
        bars.append([sc.dyn(p) for p in b.bar(range(8),np.diag(c),color=color)])
        numbers.append(sc.txt(x,.14,size=18,color=color))
    phase=sc.txt(.055,.355,size=15,color=MUTED)
    sc.fig.text(.045,.035,'Профили: общая шкала слева и справа. Var(Δлогитов): frozen-error модель. Равная диагональ не означает whitening.',fontsize=12,color=MUTED)
    def update(p):
        seconds=p*5.5
        if seconds<=2.5:
            rot=to_u(smooth(seconds/2.5));mats=[c,rot.T@c@rot]
            states[0].set_text('Без коррекции: сырой базис')
            states[1].set_text(r'OSCAR: переход в базис $U_Q$')
            phase.set_text('A · 0.0–2.5 с: справа исчезают внедиагональные корреляции')
        else:
            mix=to_h(smooth((seconds-2.5)/3));mats=[mix.T@c@mix,mix.T@diagonal@mix]
            states[0].set_text('Только Hadamard')
            states[1].set_text(r'OSCAR: $U_Q$ + Hadamard')
            phase.set_text('B · 2.5–5.5 с: Hadamard действует одновременно слева и справа')
        common_max=max(float(np.diag(m).max()) for m in mats)
        for j,m in enumerate(mats):
            images[j].set_data(m)
            for b,value in zip(bars[j],np.diag(m)):b.set_height(value/common_max)
            means[j].set_ydata([1/common_max,1/common_max])
            for label,value in zip(labels[j],np.diag(m)):label.set_text(f'{value:.2f}')
            ratio=np.diag(m).max()/np.diag(m).mean();var=np.trace(m@error)/8
            numbers[j].set_text(f'max/mean = {ratio:.2f}\nVar(Δлогитов) = {var:.3f}')
        if p>=1-1e-10:phase.set_text('C · 5.5–8.0 с: итоговое сравнение, стоп-кадр 2.5 с')
    (QA/'spectral_v3_validation.json').write_text(json.dumps({'raw_diagonal':np.diag(c).tolist(),
        'eigenvalues':lam.tolist(),'final_ratios':[1.72,1.0],'final_variances':[.33275,.25625],
        'phase_A_seconds':2.5,'phase_B_seconds':3.0,'final_hold_seconds':2.5,
        'orthogonal_paths_verified':True},indent=2))
    return sc.render(name,update)

def temporal_scene(name,data,metrics):
    sc=Scene('KVarN: FWHT, медиана и межквартильный размах','Одинаковый блок 128 × 32. Поворот сохраняет нормы токенов. VarN нормализует кодируемый блок.')
    h=hadamard(32)/np.sqrt(32);path=orthogonal_path(h)
    rms=lambda a:np.sqrt(np.mean(a*a,axis=1,keepdims=True))
    base=float(np.median(rms(data['raw'])))
    colmap=LinearSegmentedColormap.from_list('kvarn_energy',[BG,'#5c4720',GOLD,'#fff2d0'])
    bins=np.linspace(-5.8,5.8,69);centers=(bins[1:]+bins[:-1])/2
    timeline=[];heat=[];hist=[];median=[];iqr=[];stats=[];scores=[]
    for j,color in enumerate([GOLD,TEAL]):
        x=.055+j*.495
        sc.fig.text(x,.795,'Только Hadamard\nпо каналам' if j==0 else 'Hadamard + Sinkhorn VarN\nблок из 128 токенов',
                    fontsize=18,color=color,weight='bold',va='top')
        a=sc.axis([x,.52,.40,.18]);a.set(xlim=(-1,128),ylim=(0,12),xticks=[0,64,127],yticks=[1,6,12])
        a.axhline(1,color=MUTED,alpha=.6,lw=1);a.set_ylabel('RMS / медиана',fontsize=13)
        timeline.append([sc.dyn(b) for b in a.bar(np.arange(128),rms(data['raw']).ravel()/base,color=color,width=.9)])
        b=sc.axis([x,.37,.40,.09]);b.set(xticks=[],yticks=[])
        heat.append(sc.dyn(b.imshow(np.log1p(data['raw']**2),aspect='auto',cmap=colmap,vmin=0,vmax=5)))
        a=sc.axis([x,.14,.40,.17]);a.set(xlim=(-4,4),ylim=(0,1.25),xticks=[-4,-2,0,2,4],yticks=[0,.5,1])
        a.set_title('Распределение z = x / RMS токена',fontsize=13,color=MUTED,pad=8)
        xx=np.linspace(-4,4,250);a.plot(xx,np.exp(-xx**2/2)/np.sqrt(2*np.pi),color=WHITE,alpha=.4,lw=1.2,ls=':')
        hh=a.bar(centers,np.zeros(len(centers)),width=np.diff(bins)[0]*.93,color=color,alpha=.7)
        hist.append([sc.dyn(v) for v in hh])
        patches=[]
        for _ in range(2):
            patch=Rectangle((0,0),1,1.25,facecolor=color,alpha=.13,zorder=2);a.add_patch(patch);patches.append(sc.dyn(patch))
        iqr.append(patches)
        median.append([sc.dyn(a.axvline(0,color=color,lw=2.4,zorder=4)) for _ in range(2)])
        stats.append(sc.dyn(a.text(.02,.95,'',transform=a.transAxes,color=WHITE,fontsize=11.5,va='top',
                                  bbox={'facecolor':BG,'alpha':.8,'edgecolor':'none','pad':2})))
        scores.append(sc.txt(x,.09,size=18,color=color))
    status=sc.txt(.55,.485,size=14,color=MUTED)
    sc.fig.text(.055,.485,'После FWHT временные пики остаются',fontsize=13,color=MUTED,va='top')
    sc.fig.text(.045,.025,'Медиана и IQR относятся к |z|. Шкалы восстанавливаются. Сравнивается ошибка скоров, а не их сглаживание.',fontsize=11,color=MUTED)
    startq=[];endq=[]
    def update(p):
        seconds=p*12
        if seconds<=4:
            rot=path(smooth(seconds/4));left=data['raw']@rot;right=left
            status.set_text('A · FWHT на обеих половинах')
            query=data['qa']@h.T@rot
            left_var=float(np.var(query@(qblock(left)-left).T/np.sqrt(32)))
            val=left_var
        else:
            left=data['xh'];z=np.clip((seconds-4)/8,0,1)*8;k=min(int(z),7);u=smooth(z-k)
            first,second=data['states'][k:k+2]
            # Geometric interpolation keeps the intermediate dual scaling
            # separable and invertible, unlike interpolating signed tensors.
            right=first*np.exp(u*np.log(np.abs(second/first).clip(1e-12)))
            status.set_text(f'B · Итерация VarN: {min(k+1,8)} / 8')
            reconstructed=qblock(right)*(data['xh']/right)
            val=float(np.var(data['qa']@(reconstructed-data['xh']).T/np.sqrt(32)))
            left_var=metrics['temporal_score_error_variance'][0]
        assert np.allclose(rms(left),rms(data['raw']),atol=1e-9)
        for j,a in enumerate([left,right]):
            profile=rms(a).ravel();profile=profile/(base if j==0 else np.median(profile))
            for b,value in zip(timeline[j],profile):b.set_height(value)
            heat[j].set_data(np.log1p(a*a))
            values=(a/rms(a)).ravel();q1,med,q3=np.quantile(np.abs(values),[.25,.5,.75])
            density=np.histogram(values,bins=bins,density=True)[0]
            for b,value in zip(hist[j],density):b.set_height(value)
            for line,position in zip(median[j],[-med,med]):line.set_xdata([position,position])
            for patch,lo,hi in zip(iqr[j],[-q3,q1],[-q1,q3]):patch.set_x(lo);patch.set_width(hi-lo)
            centered=values-values.mean();excess=np.mean(centered**4)/np.mean(centered**2)**2-3
            stats[j].set_text(f'медиана |z| = {med:.2f}; IQR [{q1:.2f}; {q3:.2f}]\nэксцесс = {excess:+.2f}')
        scores[0].set_text(f'Var(Δскоров) = {left_var:.2f}')
        scores[1].set_text(f'Var(Δскоров) = {val:.2f}')
        if p>=1-1e-10:status.set_text('C · VarN 8/8 · итоговый стоп-кадр 2.5 с')
    for a,container in [(data['raw'],startq),(data['xh'],endq)]:
        container.extend(np.quantile(np.abs(a/rms(a)),[.25,.5,.75]).tolist())
    (QA/'temporal_v3_validation.json').write_text(json.dumps({'abs_component_quartiles_raw':startq,
        'abs_component_quartiles_after_fwht':endq,'token_norm_preservation_verified':True,
        'final_score_error_variance':metrics['temporal_score_error_variance']},indent=2))
    return sc.render(name,update)

def pipeline_scene(name,data,metrics):
    raw=data['p_raw'];rot=data['R'];bal,sr,scale,_=balance(data['p_rot'])
    reconstructed=[qblock(raw),qblock(data['p_rot'])@rot.T,
                   (qblock(bal)*sr*scale)@rot.T,(data['pvq']*sr*scale)@rot.T]
    weight=data['U']@np.diag(np.sqrt(data['eig']))
    reference=np.mean((raw@weight)**2)
    energies=[((a-raw)@weight)**2/reference for a in reconstructed]
    losses=[float(e.mean()) for e in energies]
    assert all(a>b for a,b in zip(losses,losses[1:])),losses
    sc=Scene('OSCAR + KVarN + VQ: термография ошибки','Одна фиксированная лог-шкала. Показан остаток после обратного восстановления шкал и базиса.')
    a=sc.axis([.065,.29,.46,.46]);a.set(xlabel='Спектральные компоненты ошибки',ylabel='Токены T = 128',
                                      xticks=range(8),yticks=[0,32,64,96,127])
    norm=LogNorm(vmin=1e-3,vmax=10)
    image=sc.dyn(a.imshow(energies[0].clip(1e-12),aspect='auto',cmap='inferno',norm=norm))
    cax=sc.fig.add_axes([.55,.29,.018,.46])
    cb=sc.fig.colorbar(image,cax=cax,extend='both',ticks=[.001,.01,.1,1,10])
    cb.ax.set_yticklabels(['−30','−20','−10','0','+10']);cb.ax.tick_params(colors=MUTED,labelsize=12)
    cb.set_label('Энергия остатка, dB',color=MUTED,fontsize=13,labelpad=11)
    state=sc.txt(.67,.77,size=22,color=GOLD,weight='bold')
    obj=sc.txt(.67,.61,size=17)
    met=sc.txt(.67,.44,size=26,color=TEAL)
    gain=sc.txt(.67,.285,size=17,color=MUTED)
    captions=['1 / 3  OSCAR\nспектр','2 / 3  KVarN\nтокены','3 / 3  VQ\nплотный кодбук']
    descriptions=['Перераспределяет ошибку\nпо важным направлениям.\nВременные полосы остаются.',
                  'Две шкалы охлаждают\nвременные всплески.\nПространство восстанавливается.',
                  'Совместные центроиды\nснижают остаточную энергию\nна той же логарифмической шкале.']
    ribbons=[sc.txt(.055+i*.305,.18,value,size=18,color=MUTED) for i,value in enumerate(['1  OSCAR: спектр','2  KVarN: токены','3  VQ: кодбук'])]
    sc.fig.text(.045,.075,'MSE взвешена ковариацией запросов и нормирована на энергию сигнала. Шкала не меняется между этапами.',fontsize=12,color=MUTED)
    sc.fig.text(.045,.04,'Синтетический пример, 2 бита/координату без метаданных. Теоретическая универсальность выигрыша не предполагается.',fontsize=11,color=MUTED)
    def update(p):
        z=min(p*3,2.999999);stage=int(z);u=smooth((z-stage-.08)/.77)
        e=energies[stage]*(1-u)+energies[stage+1]*u
        image.set_data(e.clip(1e-12));state.set_text(captions[stage]);obj.set_text(descriptions[stage])
        met.set_text(f'Взвешенная MSE\n{e.mean():.3f}')
        gain.set_text(f'Снижение за этап:\n{100*(1-losses[stage+1]/losses[stage]):.1f}%')
        for j,ribbon in enumerate(ribbons):ribbon.set_color(TEAL if j<=stage else MUTED)
    (QA/'pipeline_v3_validation.json').write_text(json.dumps({'weighted_relative_mse':losses,
        'reference_energy':float(reference),'fixed_scale_db':[-30,10],
        'vq_gain_over_dual_scale_percent':100*(1-losses[-1]/losses[-2]),
        'all_residuals_reconstructed_to_original_space':True},indent=2))
    return sc.render(name,update)
