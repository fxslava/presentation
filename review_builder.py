"""Rebuild the 14-slide Russian review after six one-shot videos pass QA."""
import json
import hashlib
from review_layout import *
from review_animations import QA
from review_media_layout import fullscreen_movie_slide,SCENE_NOTES
VIDEO_SLIDES={4:'quant_stage1_uniform',5:'quant_stage2_lloydmax',6:'quant_stage3_vq_packing',7:'oscar_spectral_vs_hadamard',8:'kvarn_temporal_scores',10:'pipeline_oscar_kvarn_vq'}

def heading(s,value,y=1.18,size=22):
    return text(s,value,.55,y,7.35,.65,size,TEXT_COLOR,True,space=0)
def body(s,value,y,h=.65,size=16):
    return text(s,value,.55,y,7.25,h,size,space=1)
def video_slide(title,name,source,notes,aside,aside_size=19):
    s=slide(title,source,notes)
    fullscreen_movie_slide(s,prs,ROOT/(name+'.mp4'),len(prs.slides))
    if len(prs.slides) in SCENE_NOTES:s.notes_slide.notes_text_frame.text=SCENE_NOTES[len(prs.slides)]
    return s

def build():
    report=json.loads((QA/'video_validation.json').read_text())
    assert report['passed'] and len(report['videos'])==6
    for entry in report['videos']:
        assert hashlib.sha256((ROOT/entry['file']).read_bytes()).hexdigest()==entry['sha256']
    m=json.loads((QA/'metrics.json').read_text())
    s=new_slide(title_slide=True)
    text(s,'Сжатие KV-кэша на 2 бита:\nобзор и критический разбор\nOSCAR и KVarN',.90,1.48,7.0,1.72,29,TEXT_COLOR,True,space=2)
    text(s,'Спектральная ковариация,\nнормализация по времени\nи место методов рядом с\nTurboQuant и DeepSeek-V4',.92,3.28,4.35,1.23,16,space=2)
    text(s,'Технический обзор · 30 ноября 2026',.93,4.83,4.0,.25,10,MUTED,space=0)
    s.notes_slide.notes_text_frame.text=note('O','K','T','V3','V4',extra='14-slide review. Six synthetic videos play once with2.5s final holds. Model measurements are separated from illustrative calculations and architectural hypotheses.')

    s=slide('INT2: узкое место KV-кэша при длинном контексте','OSCAR, §2, §5.4. Расчёт: L=32, B=32, T=128K, n_KV=8, d=128.',note('O',extra='2LBTn_KV d b/8 bytes. Example BF16=512GiB,2.28BPE=72.96GiB; B256 multiplies both by8. Frobenius error identity ||QΔKᵀ||_F²=tr(ΔK QᵀQ ΔKᵀ). Hadamard can fail at INT2, not universally.'))
    heading(s,'100K+ токенов, batch 32–256',size=25)
    body(s,'Каждый шаг декодирования читает историю KV из HBM.\nКонтекст и batch быстро превращают память в ограничение.',1.94,.72,17)
    table(s,[['BF16','INT2, payload','INT2, 2.28 BPE'],['512 GiB','64 GiB','≈73 GiB']],.55,2.91,[2.35,2.35,2.55],[.40,.55],16)
    heading(s,'Четыре уровня не учитывают важность направлений',4.08,18)
    body(s,'Фробениусова ошибка логитов:\n‖QΔKᵀ‖² = tr(ΔK · QᵀQ · ΔKᵀ)',4.59,.63,17)

    s=slide('OSCAR: attention-ковариация, поворот и paged INT2','OSCAR, §3–4, табл. 10. 2.28 BPE: G=128, контекст 128K.',note('O',extra='C_Q=QᵀQ/N; C_S=VᵀSᵀSV/N. U diagonalizes, H equalizes the importance diagonal, not the spectrum or all correlations. PDFp6 footnote: G128 on4B/GLM4.7 gives2.28BPE, G64 on8B/32B gives2.53BPE with finer metadata.'))
    heading(s,'Калибровка под ошибку attention',size=22)
    body(s,'Ключи: C_Q = QᵀQ / N\nЗначения: C_S = VᵀSᵀSV / N',1.86,.92,19)
    text(s,'S = softmax(QKᵀ / √d)',.55,2.66,7.2,.26,13,MUTED,space=0)
    text(s,'R = U_attn · H_Had · P_br',.55,3.03,7.2,.55,27,TEXT_COLOR,True,space=0)
    body(s,'Собственный базис + FWHT + bit-reversal группировка.\nДиагональ важности: max/mean = 1.00.',3.65,.66,16)
    table(s,[['Sink = 64','История','Recent = 256'],['BF16','INT2, ≈2.28 BPE','BF16']],.55,4.53,[2.0,3.25,2.0],[.32,.40],14)

    video_slide('Эволюция квантования (1/3): равномерная 1D-сетка INT2','quant_stage1_uniform','Синтетический пример. Один диапазон блока, 4 уровня на каждую ось.',note('T',extra=f'Shared block range ±3 aggregate std. Uniform4x4,16centroids. Held-outMSE={m["quant_mse"][0]:.6f};6000test/18000train. Payload2bits/coordinate excludes scales and codebooks. Not an optimized Gaussian uniform range.'),'4\nуровня\nна ось',18)
    video_slide('Эволюция квантования (2/3): Hadamard + 1D центроиды Lloyd-Max','quant_stage2_lloydmax','TurboQuant, §3. Иллюстрация: FWHT + знаки, затем отдельный Lloyd–Max по осям.',note('T',extra=f'Normalized FWHT plus sign flip. Sample axis variances {m["rotated_axis_variance"]}; equality is not general. Per-axis Lloyd-Max forms 16 rectangular product cells. Held-out MSE={m["quant_mse"][1]:.6f}. TurboQuant uses random rotations and optimized scalar coordinates, not necessarily these learned per-axis centroids.'),'16\nузлов',19)
    video_slide('Эволюция квантования (3/3): плотная упаковка векторным квантованием (VQ)','quant_stage3_vq_packing','Совместный Lloyd VQ в 2D. Тот же payload: 16 центроидов, 2 бита/координату.',note('T',extra=f'Joint 2D VQ, same training/test samples. Held-out MSE={m["quant_mse"][2]:.6f} vs 1D Lloyd-Max {m["quant_mse"][1]:.6f}. General correlation-adapted Voronoi polygons, not E8. High-dimensional gains and lookup costs need separate measurements.'),'2 бита\nна канал',17)

    video_slide('Плюс 1: спектральная важность и диагонализация в OSCAR','oscar_spectral_vs_hadamard','OSCAR, табл. 10. Дисперсия ошибки в видео: синтетическая frozen-error модель.',note('O',extra='Shared C_Q and fixed coded-error covarianceE. U produces diagonal eigenvalues, thenH equalizes its diagonal and can reintroduce off-diagonal correlations. Equal importance is not whitening.1.72/1.00 matchesTable10 metric;0.33275/0.25625 error variance is synthetic frozen-error surrogate, not a general guarantee.'),'1.72\n↓\n1.00',22)
    video_slide('Плюс 2: контроль временных пиков и дисперсии скоров в KVarN','kvarn_temporal_scores','KVarN, §3.3. Var(Δскоров) учитывает обратное восстановление обеих шкал.',note('K',extra=f'Synthetic128x32 tile. H preserves norms. Row/column variance scaling saves invertible factors. BlockINT2 vs dual-scaledINT2 score-error variance={m["temporal_score_error_variance"]}; metadata differs and is excluded from payload rate. True scores are restored rather than smoothed. Display interpolates states; endpoint errors are calculated.'),'128\nтокенов\nв блоке',18)

    s=slide('Плюс 3: вплавление матриц вращения в веса (MoE и Decoupled RoPE)','OSCAR, §4. DeepSeek-V3, §2.1.1. Условия свёртки зависят от attention-пути.',note('O','V3',extra='Row weights W_V′=W_VR_V;W_O′=R_VᵀW_O. S(VR_V)R_VᵀW_O=SVW_O. Standard attention has no SwiGLU beforeW_O; MoEFFN is separate. Noncommuting gates/norms need checking. MLA separates c_KV from positional k_pe. Content rotations can be absorbed into content/query projections leavingRoPE untouched. Exact prequantization fusion does not guarantee quantized quality or universal postRoPE fusion.'))
    heading(s,'Значения: линейный путь до W_O',size=21)
    body(s,'W′_V = W_V R_V          W′_O = R_Vᵀ W_O\nS · (V R_V) · R_Vᵀ W_O = S V W_O',1.84,.91,20)
    body(s,'SwiGLU находится в отдельном FFN / MoE-блоке.\nВ стандартном attention-пути свёртка не добавляет онлайн-умножений.',2.87,.65,15)
    table(s,[['Decoupled RoPE в MLA','Что происходит с поворотом'],['Контентный латент c_KV','R сворачивается в проекции контента'],['Позиционный подвектор k_pe','RoPE-путь сохраняется отдельно']],.55,3.72,[2.8,4.45],[.35,.46,.46],13)
    body(s,'Свёртка точна до квантования. Совместимость с gating / norm проверяется отдельно.',5.08,.22,10.5)

    video_slide('Плюс 4: независимость OSCAR, KVarN и векторного квантования','pipeline_oscar_kvarn_vq','Композиция разных примитивов. Совместный выигрыш на LLM требует отдельной абляции.',note('O','K','T',extra='Candidate uses one agreed rotation, dual scales, joint 2D VQ. Importance ratio, token standard-deviation spread and reconstruction MSE are different objectives, not one guaranteed monotonic loss. Ordinary MSE can worsen after rotation while attention surrogate improves. Equal diagonals/scales do not prove Gaussianity. No blind duplicate H. Full pipeline is not proven universally optimal.'),'3\nэтапа',19)
    add_critique_and_conclusion()
    for sl in prs.slides:
        for sh in sl.shapes:
            tfs=[]
            if sh.has_text_frame:tfs.append(sh.text_frame)
            if sh.has_table:tfs.extend(c.text_frame for row in sh.table.rows for c in row.cells)
            for tf in tfs:
                format_math(tf)
                for pa in tf.paragraphs:
                    pa.font.name='Calibri'
                    for run in pa.runs:run.font.name='Calibri'
    assert len(prs.slides)==14
    path=ROOT/'OSCAR_KVarN_Technical_Review_RU_3.pptx';prs.save(path)
    print(f'Saved {path}:14 slides,six embedded one-shot videos')

def add_critique_and_conclusion():
    s=slide('Критика 1: реальный вклад BF16-окон и данных из статьи OSCAR','2605.17757v2.pdf: табл. 2, 4, 5, 30 и 32. Разные модели и протоколы не взаимозаменяемы.',note('O',extra='Evidence pages6,8,37,38 inspected visually. Table5 Qwen3-4B mean: no windows0,default71.86. Table30 Gemma AIME25:sink-only0,recent-only38.33,single runs. No equivalent window ablation for32B/358B found in these tables. Table2 GLM means:QuaRot75.14,TurboQuant78.15 at3.25BPE single run,OSCAR78.16 at2.28BPE. Delta toQuaRot is3.02pp,not0.01pp. Table4 matched protection/clipping onQwen3-8B:Hadamard32.82,OSCAR70.01. Table32 is simulated teacher-forced WikiText2,64K prefix,512 scored tokens. V-only closely matches BF16; K-only causes most loss. This does not isolate large-model spectral or window contributions.'))
    text(s,'Окна: Qwen3-4B / Gemma-4-12B',.55,1.16,3.6,.35,14,TEXT_COLOR,True,space=0)
    text(s,'GLM-4.7, 358B: среднее по 5 задачам',4.34,1.16,3.5,.35,14,TEXT_COLOR,True,space=0)
    table(s,[['Конфигурация','Точность, %'],['Qwen: (0, 0)','0.00'],['Qwen: (64, 256)','71.86'],['Gemma: sink-only','0.00'],['Gemma: recent-only','38.33']],.55,1.57,[2.45,1.12],[.30,.30,.30,.30,.30],11)
    table(s,[['Метод','Среднее','BPE'],['QuaRot-INT2','75.14','2.25'],['TurboQuant*','78.15','3.25'],['OSCAR','78.16','2.28']],4.34,1.57,[1.65,1.0,.8],[.30,.36,.36,.36],11)
    text(s,'*Один запуск. Разный битовый бюджет.',4.34,3.02,3.4,.24,9.5,MUTED,space=0)
    body(s,'OSCAR: +3.02 п.п. к QuaRot и +0.01 п.п. к TurboQuant.\nТабл. 4, Qwen3-8B с одинаковыми окнами: Hadamard 32.82%, OSCAR 70.01%.',3.30,.54,11.5)
    table(s,[['Qwen3-8B, 64K: табл. 32','PPL','KL'],['BF16','8.217','0'],['V-only INT2','8.218','0.0039'],['K-only INT2','23.318','1.1371']],.55,3.80,[4.0,1.55,1.7],[.27,.28,.28,.28],11.5)
    body(s,'Абляция BF16-окон для 32B / 358B не приведена. K и V нельзя считать равно чувствительными.',5.17,.17,9.5)

    s=slide('Критика 2: обученный проектор сжатия и QAT в DeepSeek-V4','DeepSeek-V3, §2.1.1. DeepSeek-V4, §2.3 и §5.2.1. OSCAR, табл. 33.',note('V3','V4','O',extra='A trained low-rank projector is not guaranteed optimal for INT2 packing. V4 §5.2.1 applies FP4 QAT to MoE expert weights and the QK indexer path of CSA, not proven INT2 optimization of every KV latent coordinate. Native CSA/HCA compression and RMSNorm may reduce preprocessing benefit: this is a hypothesis. Table33 GLM-5.2(753B) with covariance rotation+Lloyd-Max:GPQA81.3→68.7 at32K generation cap. Median trace1.69x,truncation14→28%,option agreement on jointly answered questions97.1%. This confounds attributing the drop to rotation alone.'))
    heading(s,'Гипотеза: обучение сокращает запас выигрыша',size=21)
    table(s,[['Что уже обучено','Что это не доказывает'],['MLA: проектор W_DKV и латент c_KV','Оптимальность для любого INT2-кодбука'],['V4: CSA/HCA + FP4 QAT indexer / MoE','QAT всех KV-координат под 2 бита']],.55,2.00,[3.55,3.70],[.38,.57,.57],13)
    heading(s,'GLM-5.2 (753B): GPQA 81.3% → 68.7%',3.77,21)
    body(s,'Covariance rotation + Lloyd–Max, лимит генерации 32K.\nУсечение ответов: 14% → 28%. Это не изолированный тест базиса.',4.41,.53,14)
    body(s,'Нулевой эффект OSCAR, KVarN или TurboQuant на V4 пока не доказан.',5.10,.20,11.5)

    s=slide('Критика 3: борьба с ветряными мельницами вместо плотной упаковки','Инженерный тезис. Методы оптимизируют разные цели и имеют разную цену исполнения.',note('O','K','T','V4',extra='Engineering prioritization, not proof that preconditioning is exhausted. Fixed-rate transforms do not increase raw bits, but can materially improve attention distortion. VQ changes joint codeword geometry at fixed payload rate. Learned native compression may reduce incremental preprocessing benefit, but no controlled V4 comparison here proves all rotations/scaling redundant. FWHT is common, not a universally identical runtime tax. Weight fusion, scales, lookup and memory layout determine actual cost.'))
    heading(s,'Битовый бюджет остаётся 2. Меняется геометрия ошибки.',size=20)
    table(s,[['Примитив','Что оптимизирует'],['OSCAR: базис и FWHT','Важность направлений для attention'],['KVarN: две шкалы','Динамический диапазон блока'],['VQ / lattice','Совместное расположение кодовых слов']],.55,2.09,[3.0,4.25],[.40,.56,.56,.56],14)
    body(s,'Для V4 ценность предобработки нужно проверять поверх нативного сжатия.\nНизкий ранг и sparse selection сами по себе не доказывают её избыточность.',4.46,.56,14)
    body(s,'FWHT, свёртка весов, шкалы и lookup дают разную цену на конкретном железе.',5.12,.20,11)

    s=slide('Заключение: фокус на оптимальной реализации векторного квантования','Приоритет исследований и разработки. Убывающую отдачу нужно проверять парными абляциями.',note('O','K','T','V4',extra='Invest in hardware-efficient joint vector/lattice codebooks and fast lookup/decode kernels. Measure net rate-distortion, complete effective BPE and real serving throughput. Retain preprocessing when its measured incremental benefit justifies cost. Sources do not establish that all axis/time methods are exhausted or purely cosmetic. V4 requires separate treatment of compressed entries, SWA/tail state and index cache.'))
    heading(s,'Следующий приоритет: VQ, которое выгодно исполнять',size=22)
    body(s,'Совместные кодбуки и решётки используют геометрию нескольких координат.\nЦель: меньше ошибки при 2 битах и приемлемая цена декодирования.',2.03,.76,17)
    text(s,'Кодбук и ядро проектируются вместе',.55,3.12,7.2,.40,20,TEAL_COLOR,True,space=0)
    body(s,'Быстрый lookup, распаковка, фьюзинг с attention и регулярные страницы.\nМетрики: качество генерации, полный BPE и задержка на целевом устройстве.',3.66,.70,15)
    text(s,'Спасибо за внимание!',.55,4.62,7.2,.46,28,TEXT_COLOR,True,space=0)
    text(s,'Вопросы и обсуждение.',.55,5.13,7.2,.23,14,space=0)

if __name__=='__main__':build()
