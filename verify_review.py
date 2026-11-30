"""Decode every active movie; verify final holds, single play and safe layout."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from pptx import Presentation
import deck_style as ds
from review_animations import SPECS,FPS,HOLD,QA

ROOT=Path(__file__).resolve().parent
VIDEO_SLIDES={4:'quant_stage1_uniform',5:'quant_stage2_lloydmax',6:'quant_stage3_vq_packing',7:'oscar_spectral_vs_hadamard',8:'kvarn_temporal_scores',10:'pipeline_oscar_kvarn_vq'}
NS={'p':'http://schemas.openxmlformats.org/presentationml/2006/main'}

def videos():
    results=[]
    for name,seconds in SPECS.items():
        path=ROOT/(name+'.mp4');frames=int(seconds*FPS)+HOLD
        info=subprocess.run([ds.ffmpeg_exe(),'-hide_banner','-i',str(path)],capture_output=True,text=True).stderr
        assert all(k in info for k in ['1920x1080','20 fps','h264','yuv420p']),info
        assert ds.video_duration_ms(str(path))==round(frames/FPS*1000)
        run=subprocess.run([ds.ffmpeg_exe(),'-v','error','-i',str(path),'-progress','pipe:1','-f','null','-'],capture_output=True,text=True,check=True)
        assert not run.stderr,run.stderr
        assert int(re.findall(r'^frame=(\d+)',run.stdout,re.M)[-1])==frames
        # Decode every frame of the final 2.5 s, not just two screenshots.
        buf=subprocess.run([ds.ffmpeg_exe(),'-v','error','-i',str(path),'-vf',f'select=gte(n\\,{frames-HOLD}),scale=320:180',
                            '-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],capture_output=True,check=True).stdout
        tail=np.frombuffer(buf,dtype=np.uint8).reshape(-1,180,320,3)
        assert len(tail)==50,(name,len(tail))
        diff=np.abs(tail.astype(float)-tail[-1].astype(float)).mean(axis=(1,2,3))
        assert float(diff.max())<.8,(name,'non-static final hold',diff.max())
        for label,idx in [('first',0),('final',frames-1)]:
            subprocess.run([ds.ffmpeg_exe(),'-v','error','-y','-i',str(path),'-vf',f'select=eq(n\\,{idx})','-frames:v','1',str(QA/f'{name}_{label}_decoded.png')],check=True)
        first=np.asarray(Image.open(QA/f'{name}_first_decoded.png').resize((320,180))).astype(float)
        last=np.asarray(Image.open(QA/f'{name}_final_decoded.png').resize((320,180))).astype(float)
        changed=float(np.abs(first-last).mean());assert changed>.15,(name,'returned to initial state')
        entry={'file':path.name,'frames':frames,'duration_s':frames/FPS,'fps':20,'size':[1920,1080],
               'hold_frames':50,'hold_seconds':2.5,'max_tail_frame_mae_8bit':float(diff.max()),
               'first_final_mae_8bit':changed,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        results.append(entry);print(f'PASS {name}: {frames} frames, 50 static tail frames',flush=True)
    (QA/'video_validation.json').write_text(json.dumps({'passed':True,'videos':results},indent=2))

def motion():
    """Check the requested motion in decoded pixels, separately from code."""
    def frame(name,index):
        out=QA/f'{name}_motion_{index:03}.png'
        subprocess.run([ds.ffmpeg_exe(),'-v','error','-y','-i',str(ROOT/(name+'.mp4')),
                        '-vf',f'select=eq(n\\,{index})','-frames:v','1',str(out)],check=True)
        return np.asarray(Image.open(out).convert('RGB')).astype(float)
    def delta(a,b,box):
        x1,y1,x2,y2=box
        return float(np.abs(a[y1:y2,x1:x2]-b[y1:y2,x1:x2]).mean())
    s=[frame('oscar_spectral_vs_hadamard',i) for i in [0,50,109,159]]
    left=(110,290,875,660);right=(1060,290,1825,660)
    result={'spectral_left_phase_A_mae':delta(s[0],s[1],left),
            'spectral_right_phase_A_mae':delta(s[0],s[1],right),
            'spectral_left_phase_B_mae':delta(s[1],s[2],left),
            'spectral_right_phase_B_mae':delta(s[1],s[2],right)}
    assert result['spectral_left_phase_A_mae']<.8,result
    assert all(result[k]>2 for k in ['spectral_right_phase_A_mae','spectral_left_phase_B_mae','spectral_right_phase_B_mae']),result
    t=[frame('kvarn_temporal_scores',i) for i in [0,80,239]]
    histleft=(110,750,870,925);histright=(1060,750,1820,925)
    timeline=(110,330,870,510);heatleft=(110,590,870,675)
    result.update({'kvarn_left_hist_phase_A_mae':delta(t[0],t[1],histleft),
                   'kvarn_right_hist_phase_A_mae':delta(t[0],t[1],histright),
                   'kvarn_token_norm_bars_phase_A_mae':delta(t[0],t[1],timeline),
                   'kvarn_left_post_FWHT_hold_mae':delta(t[1],t[2],heatleft)})
    assert result['kvarn_left_hist_phase_A_mae']>1 and result['kvarn_right_hist_phase_A_mae']>1,result
    assert result['kvarn_token_norm_bars_phase_A_mae']<.8,result
    assert result['kvarn_left_post_FWHT_hold_mae']<.8,result
    p=[frame('pipeline_oscar_kvarn_vq',i) for i in [200,299]]
    x1,y1,x2,y2=130,275,1000,760
    luma=[float((a[y1:y2,x1:x2]@np.array([.2126,.7152,.0722])).mean()) for a in p]
    result['pipeline_VQ_heatmap_luminance_before_after']=luma
    assert luma[1]<luma[0]-5,result
    (QA/'encoded_motion_validation.json').write_text(json.dumps({'passed':True,**result},indent=2))
    print(json.dumps(result,indent=2))

def deck(path=None,source=None):
    path=Path(path or ROOT/'OSCAR_KVarN_Technical_Review_RU_3.pptx');p=Presentation(path)
    assert len(p.slides)==14 and (p.slide_width,p.slide_height)==(9144000,5143500)
    bounds=[];hex_overlap=[]
    for num,s in enumerate(p.slides,1):
        assert s.notes_slide.notes_text_frame.text.strip()
        for sh in s.shapes:
            if min(sh.left,sh.top)<0 or sh.left+sh.width>p.slide_width+100 or sh.top+sh.height>p.slide_height+100:bounds.append((num,sh.name))
            if num>1 and (sh.has_text_frame or sh.has_table):
                if (sh.top+sh.height)/914400>3.75 and (sh.left+sh.width)/914400>8.05:hex_overlap.append((num,sh.name))
        if num in VIDEO_SLIDES:
            assert len(s.shapes)==3,(num,'redundant shapes')
            movie=[sh for sh in s.shapes if sh._element.xpath('.//a:videoFile')]
            assert len(movie)==1
            assert (movie[0].left,movie[0].top,movie[0].width,movie[0].height)==(0,0,p.slide_width,p.slide_height)
            texts=[sh.text for sh in s.shapes if sh.has_text_frame]
            assert texts==[f'{num:02} / 14'],(num,texts)
            assert {sh.name for sh in s.shapes}=={'Full-screen animation','Huawei logo','Slide number'}
    assert not bounds,bounds
    assert not hex_overlap,hex_overlap
    with ZipFile(path) as z:
        assert z.testzip() is None
        media=[v for v in z.namelist() if v.endswith('.mp4')];assert len(media)==6
        hashes={hashlib.sha256(z.read(n)).hexdigest() for n in media}
        expected={hashlib.sha256((ROOT/(n+'.mp4')).read_bytes()).hexdigest() for n in SPECS}
        assert hashes==expected
        for sid,name in VIDEO_SLIDES.items():
            doc=ET.fromstring(z.read(f'ppt/slides/slide{sid}.xml'))
            nodes=doc.findall('.//p:video/p:cMediaNode/p:cTn',NS);assert len(nodes)==1
            node=nodes[0]
            assert node.get('repeatCount')=='1000' and node.get('fill')=='hold'
            assert node.get('dur')==str(ds.video_duration_ms(str(ROOT/(name+'.mp4'))))
            assert node.get('restart')=='never'
            assert not any(k in el.attrib for el in doc.iter() for k in ['autoRev','autoReverse','rewind'])
            assert 'playFrom(0.0)' in ET.tostring(doc,encoding='unicode')
        unchanged=[]
        if source:
            with ZipFile(source) as original:
                for sid in range(1,15):
                    if sid in VIDEO_SLIDES:continue
                    for part in [f'ppt/slides/slide{sid}.xml',f'ppt/slides/_rels/slide{sid}.xml.rels',
                                 f'ppt/notesSlides/notesSlide{sid}.xml']:
                        assert z.read(part)==original.read(part),('source slide changed',part)
                    unchanged.append(sid)
    r={'passed':True,'slides':14,'video_slides':VIDEO_SLIDES,'single_play_ooxml_repeat_count':1000,
       'no_reverse_or_rewind':True,'final_poster_frames':True,'bounds_errors':bounds,'hex_region_text_overlaps':hex_overlap,
       'full_bleed_video_slides':list(VIDEO_SLIDES),'only_logo_and_folio_overlays':True,
       'source_slides_preserved_byte_for_byte':unchanged,'native_powerpoint_playback_tested':False}
    (QA/'deck_validation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--videos',action='store_true');ap.add_argument('--deck',action='store_true')
    ap.add_argument('--file');ap.add_argument('--source');ap.add_argument('--motion',action='store_true');a=ap.parse_args()
    if a.videos:videos()
    if a.deck:deck(a.file,a.source)
    if a.motion:motion()
