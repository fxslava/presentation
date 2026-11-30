"""Full-bleed movie slides with only the original Huawei mark and a folio."""
from pathlib import Path
import numpy as np
from PIL import Image
from pptx.util import Inches
from pptx.dml.color import RGBColor
from review_layout import ROOT,movie,text,MUTED
import deck_style as ds

def logo_path():
    path=ROOT/'huawei_logo_review.png'
    if path.exists():return path
    # Extract the supplied brand artwork; no logo is redrawn or substituted.
    source=Image.open(ds.background_path()).convert('RGBA');w,h=source.size
    crop=source.crop((int(.025*w),int(.035*h),int(.18*w),int(.125*h)))
    arr=np.array(crop);rgb=arr[:,:,:3].astype(float)
    opacity=np.clip((rgb[:,:,0]-rgb[:,:,2]-14)/22,0,1)*np.clip((rgb[:,:,0]-70)/45,0,1)
    arr[:,:,3]=np.round(opacity*255).astype(np.uint8)
    cut=Image.fromarray(arr);bbox=cut.getchannel('A').getbbox();assert bbox
    cut.crop(bbox).save(path)
    return path

def fullscreen_movie_slide(slide,deck,filename,number):
    """Preserve slide notes/layout and replace its drawing/timing content."""
    for shape in list(slide.shapes):slide.shapes._spTree.remove(shape._element)
    for node in list(slide._element):
        if node.tag.rsplit('}',1)[-1] in ('timing','transition'):slide._element.remove(node)
    for rel in list(slide.part.rels.values()):
        if rel.reltype.rsplit('/',1)[-1] in ('image','video','media','hyperlink'):
            slide.part.drop_rel(rel.rId)
    slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor.from_string('0D0D0D')
    video=movie(slide,str(filename),x=0,y=0,w=deck.slide_width/914400)
    assert video.left==0 and video.top==0
    assert video.width==deck.slide_width and video.height==deck.slide_height
    video.name='Full-screen animation'
    logo=slide.shapes.add_picture(str(logo_path()),Inches(.22),Inches(.18),width=Inches(1.43))
    logo.name='Huawei logo'
    folio=text(slide,f'{number:02} / 14',9.22,.20,.57,.22,8.5,MUTED,space=0)
    folio.name='Slide number'
    assert len(slide.shapes)==3
    return video

SCENE_NOTES={
7:'''https://arxiv.org/abs/2605.17757v2
Синтетическая frozen-error иллюстрация, d=8. Обе стороны начинают с одной C_Q. В фазе A (0–2.5 с) справа действует непрерывный ортогональный переход к U_Q, слева сохраняется исходный базис. В фазе B (2.5–5.5 с) одинаковый ортогональный путь к нормированному Hadamard действует одновременно на обеих сторонах. Итоговые max/mean равны 1.72 и 1.00, дисперсии frozen-error модели 0.33275 и 0.25625. Эти числа не являются универсальной гарантией снижения ошибки LLM. После Hadamard внедиагональные корреляции могут вернуться: равная диагональ не означает whitening. Финальный кадр удерживается 2.5 с.''',
8:'''https://arxiv.org/abs/2606.03458v1
Синтетический блок 128×32. В фазе A один и тот же непрерывный ортогональный FWHT-путь действует на обеих сторонах и точно сохраняет нормы токенов. Гистограмма показывает z=x/RMS_token. Подвижные линии ±median(|z|) и симметричные полосы [Q1(|z|),Q3(|z|)] демонстрируют изменение распределения координат, а не изменение энергии токена. Эксцесс в этом примере падает с +3.01 до −0.35; универсальная субгауссовость не утверждается. В фазе B только справа выполняется 8 итераций VarN. Промежуточные шкалы интерполируются геометрически и обратно восстанавливаются. Дисперсия ошибки attention-скоров рассчитывается на каждом кадре, итог 51.15 против 3.87. Истинные скоры не сглаживаются. Финальный кадр удерживается 2.5 с.''',
10:'''https://arxiv.org/abs/2605.17757v2
https://arxiv.org/abs/2606.03458v1
https://arxiv.org/abs/2504.19874v1
Тепловая карта показывает энергию остатка после квантования и обратного восстановления исходного пространства, взвешенную ковариацией запросов. Ошибка разложена по собственным направлениям C_Q и нормирована на энергию сигнала. Одна фиксированная LogNorm-шкала −30…+10 dB применяется ко всем этапам. Стрелки на colorbar отмечают отсечённые значения. Метрика MSE соответствует среднему изображённой энергии. В данном синтетическом примере OSCAR уменьшает взвешенную ошибку умеренно, KVarN — сильнее, затем совместный VQ снижает остаток ещё примерно в 5 раз. Обычная невзвешенная MSE после спектрального поворота может вырасти. Полная связка не является доказанным оптимальным рецептом для всех моделей. Payload 2 бита/координату не включает шкалы и кодбук. Финальный кадр удерживается 2.5 с.'''
}
