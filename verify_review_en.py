"""English deck QA: decoded holds/motion, native media, text and figures."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile
import numpy as np
from PIL import Image
from lxml import etree as E
import deck_style as ds
import review_en_animations as en
from review_en_package import N

ROOT=Path(__file__).resolve().parent;QA=en.QA;ASSETS=en.ASSETS
MOVIES={v:k for k,v in en.SLIDES.items()}

def videos():
    # The established checker decodes every movie and every tail frame.
    import verify_review as v
    v.ROOT=ASSETS;v.QA=QA;v.SPECS=en.SPECS
    v.videos()

def frame(stem,index):
    out=QA/f'{stem}_check_{index:03}.png'
    subprocess.run([ds.ffmpeg_exe(),'-v','error','-y','-i',str(ASSETS/f'{stem}.mp4'),
        '-vf',f'select=eq(n\\,{index})','-frames:v','1',str(out)],check=True)
    return np.asarray(Image.open(out).convert('RGB')).astype(float)

def crop(a,box):
    x1,y1,x2,y2=box;return a[y1:y2,x1:x2]
def delta(a,b,box):return float(np.abs(crop(a,box)-crop(b,box)).mean())
def grouped(values):
    groups=np.split(values,np.where(np.diff(values)>1)[0]+1)
    return [float(v.mean()) for v in groups if len(v)]

def motion():
    r={}
    q=[frame('quant_stage2_lloydmax',i) for i in [0,80,179]]
    def grid_positions(a,vertical):
        c=crop(a,(310,245,995,310) if vertical else (330,220,395,905))
        gold=(c[:,:,0]>130)&(c[:,:,1]>105)&(c[:,:,2]<100)
        return grouped(np.where(gold.mean(axis=0 if vertical else 1)>.65)[0])
    gx=[grid_positions(a,True) for a in q];gy=[grid_positions(a,False) for a in q]
    for positions in [gx,gy]:
        assert all(len(a)==3 for a in positions),positions
        assert np.max(np.abs(np.array(positions[0])-positions[1]))<2,positions
        assert np.max(np.abs(np.array(positions[1])-positions[2]))>40,positions
    r['lloyd_max_vertical_threshold_columns']=gx;r['lloyd_max_horizontal_threshold_rows']=gy
    r['lloyd_max_cloud_rotation_mae']=delta(q[0],q[1],(440,360,850,810))
    assert r['lloyd_max_cloud_rotation_mae']>2
    t=[frame('kvarn_temporal_scores',i) for i in [0,80,239]]
    r['kvarn_left_histogram_FWHT_mae']=delta(t[0],t[1],(110,750,870,925))
    r['kvarn_right_histogram_FWHT_mae']=delta(t[0],t[1],(1060,750,1820,925))
    r['kvarn_token_bars_FWHT_mae']=delta(t[0],t[1],(110,330,870,510))
    assert min(r['kvarn_left_histogram_FWHT_mae'],r['kvarn_right_histogram_FWHT_mae'])>1
    assert r['kvarn_token_bars_FWHT_mae']<.8
    def median_column(a):
        c=crop(a,(115,760,395,918));white=(c.min(2)>160)&(np.ptp(c,axis=2)<30)
        cols=np.where(white.mean(0)>.7)[0];assert len(cols)>0
        return float(cols.mean()+115)
    med=[median_column(a) for a in t[:2]];assert med[1]-med[0]>25,med
    r['kvarn_median_raw_magnitude_pixels_before_after']=med
    r['kvarn_right_VarN_bar_change_mae']=delta(t[1],t[2],(1060,330,1820,510))
    assert r['kvarn_right_VarN_bar_change_mae']>3
    p=[frame('pipeline_step1_2_oscar_kvarn',i) for i in [0,112,239]]
    box=(130,270,995,795)
    r['pipeline_OSCAR_transition_mae']=delta(p[0],p[1],box)
    r['pipeline_KVarN_transition_mae']=delta(p[1],p[2],box)
    assert min(r['pipeline_OSCAR_transition_mae'],r['pipeline_KVarN_transition_mae'])>5,r
    v=[frame('pipeline_step3_vq_dedicated',i) for i in [0,199]]
    box=(130,270,995,780);lum=[float((crop(a,box)@np.array([.2126,.7152,.0722])).mean()) for a in v]
    assert lum[1]<lum[0]-5,lum
    r['VQ_residual_luminance_before_after']=lum
    # The source branding should stay static across every encoded movie.
    logo=(57,55,322,116);folio=(1745,53,1810,75)
    brand=[]
    for stem in en.SPECS:
        meta=json.loads((QA/f'{stem}.json').read_text());first=frame(stem,0);last=frame(stem,meta['frames']-1)
        diff=delta(first,last,logo);assert diff<1.2,(stem,diff)
        brand.append({'stem':stem,'logo_static_mae':diff})
    r['branding']=brand
    (QA/'encoded_motion_validation.json').write_text(json.dumps({'passed':True,**r},indent=2))
    print(json.dumps(r,indent=2))

def scene_text():
    """Inspect every authored text object at phase boundaries without re-encoding."""
    saved=en.base.Scene.render;records=[]
    import matplotlib.text as mt
    def inspect(sc,name,update):
        labels=set();bounds=[]
        for u in [0,.16,.333333,.50,.666667,.83,1]:
            update(u);sc.fig.canvas.draw();renderer=sc.fig.canvas.get_renderer()
            for a in sc.fig.findobj(match=lambda x:isinstance(x,mt.Text)):
                value=a.get_text()
                if not value:continue
                assert not re.search('[\u0400-\u04ff]',value),(name,value)
                labels.add(value)
                # Ignore invisible tick objects but check all visible labels.
                if a.get_visible():
                    b=a.get_window_extent(renderer)
                    if b.x0 < -2 or b.y0 < -2 or b.x1 > 1922 or b.y1 >1082:bounds.append({'text':value,'bbox':list(b.bounds)})
        assert not bounds,(name,bounds)
        records.append({'stem':name,'labels':sorted(labels),'cyrillic_labels':0,'off_canvas_text':bounds})
        en.plt.close(sc.fig)
    en.base.Scene.render=inspect
    try:
        for stem in en.SPECS:en.render_one(stem)
    finally:en.base.Scene.render=saved
    (QA/'animation_text_validation.json').write_text(json.dumps({'passed':True,'scenes':records},indent=2))
    print('PASS all animation labels: English, within canvas')

def deck(path):
    report={'passed':True,'slides':15,'video_slides':MOVIES,'cyrillic':[],'native_powerpoint_playback_tested':False}
    with ZipFile(path) as z:
        assert z.testzip() is None
        pr=E.fromstring(z.read('ppt/presentation.xml'))
        assert len(pr.findall('p:sldIdLst/p:sldId',N))==15
        size=pr.find('p:sldSz',N);assert (int(size.get('cx')),int(size.get('cy')))==(9144000,5143500)
        videos=[n for n in z.namelist() if n.endswith('.mp4')];assert len(videos)==7,videos
        for name in z.namelist():
            if not name.endswith('.xml'):continue
            data=z.read(name);r=E.fromstring(data)
            assert not re.search('[\u0400-\u04ff]',data.decode('utf8')),name
            for txt in r.xpath('//a:t/text()',namespaces=N):
                if re.search('[\u0400-\u04ff]',txt):report['cyrillic'].append((name,txt))
        assert not report['cyrillic'],report['cyrillic']
        for number in range(1,16):
            r=E.fromstring(z.read(f'ppt/slides/slide{number}.xml'))
            if number in MOVIES:
                shapes=r.findall('p:cSld/p:spTree/p:pic',N);assert len(shapes)==1,(number,'overlays')
                assert not r.findall('p:cSld/p:spTree/p:sp',N)
                x=shapes[0].find('p:spPr/a:xfrm',N)
                assert x.find('a:off',N).attrib=={'x':'0','y':'0'}
                assert x.find('a:ext',N).attrib=={'cx':'9144000','cy':'5143500'}
                stem=MOVIES[number];meta=json.loads((QA/f'{stem}.json').read_text())
                media=r.find('.//p:video/p:cMediaNode/p:cTn',N)
                assert media.get('repeatCount')=='1000' and media.get('fill')=='hold' and media.get('restart')=='never'
                assert media.get('dur')==str(round(meta['duration_s']*1000))
                assert not any(a in el.attrib for el in r.iter() for a in ['autoRev','autoReverse','rewind','repeatDur'])
                assert len(r.xpath('//p:cmd[@cmd="playFrom(0.0)"]',namespaces=N))==1
                assert hashlib.sha256(z.read(f'ppt/media/en_anim{number:02}.mp4')).hexdigest()==hashlib.sha256((ASSETS/f'{stem}.mp4').read_bytes()).hexdigest()
            else:
                txt='\n'.join(r.xpath('//a:t/text()',namespaces=N));assert f'{number:02} / 15' in txt
                if number in [2,9,12,13,14]:assert r.findall('.//a:tbl',N),(number,'native table missing')
        source=ROOT/'OSCAR_KVarN_Technical_Review_RU_3.pptx'
        manifest=json.loads((QA/'package_manifest.json').read_text())
        assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['source_sha256']
        report['source_preserved']=True
        notes_parts=[name for name in z.namelist() if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',name)]
        assert len(notes_parts)==15
        for name in notes_parts:
            doc=E.fromstring(z.read(name));pars=doc.findall('.//a:p',N)
            text=[''.join(p.xpath('.//a:t/text()',namespaces=N)) for p in pars]
            for label in ['Notes','Sources']:
                assert label in text,(name,label)
                header=pars[text.index(label)]
                assert any(el.get('b')=='1' for el in header.iter()),(name,label,'bold heading')
            idx=text.index('Sources');assert text[idx-2:idx]==['',''],(name,'source spacing')
            assert doc.findall('.//a:buChar',N),(name,'native bullets')
        report['english_notes_with_bold_headers_and_native_bullets']=15
        report['single_play_repeat_units']=1000;report['video_holds_seconds']=2.5;report['full_bleed_movies_without_overlays']=True
    (QA/'deck_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--videos',action='store_true');p.add_argument('--motion',action='store_true');p.add_argument('--text',action='store_true');p.add_argument('--deck',type=Path);a=p.parse_args()
    if a.videos:videos()
    if a.motion:motion()
    if a.text:scene_text()
    if a.deck:deck(a.deck)
