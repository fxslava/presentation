"""Native helpers for the 14-slide review, reusing the original theme."""
import ast
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
import deck_style as ds

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
TEXT_COLOR=RGBColor.from_string('D4AF37')
GRAY_COLOR=RGBColor.from_string('DCDCDC')
MUTED=RGBColor.from_string('B5B2A8')
TEAL_COLOR=RGBColor.from_string('2DD4BF')
CREAM=RGBColor.from_string('EEE8AA')
TITLE_LEFT,TITLE_WIDTH=1.85,7.65
AUTOPLAY_VIDEO=True
HELPERS={'add_background','new_slide','add_title','add_block','_set_autoplay'}
tree=ast.parse((ROOT/'setup.py').read_text(encoding='utf-8-sig'))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in HELPERS],type_ignores=[]),'setup.py:reused_helpers','exec'))
prs=Presentation()
prs.slide_width=Inches(ds.SLIDE_W_IN);prs.slide_height=Inches(ds.SLIDE_H_IN)
blank_slide_layout=prs.slide_layouts[6]

SOURCES={
 'O':'https://arxiv.org/abs/2605.17757v2',
 'K':'https://arxiv.org/abs/2606.03458v1',
 'T':'https://arxiv.org/abs/2504.19874v1',
 'V4':'https://arxiv.org/abs/2606.19348',
 'V3':'https://arxiv.org/abs/2412.19437',
}

def text(slide, value, x,y,w,h,size=16,color=GRAY_COLOR,bold=False,space=5):
    shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=shape.text_frame;tf.clear();tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(.015)
    tf.margin_top=tf.margin_bottom=Inches(.015)
    for i,line in enumerate(value.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=line;p.font.name='Calibri';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color
        p.space_after=Pt(space);p.line_spacing=1.08
    return shape

def slide(title,source,notes=''):
    s=new_slide();tf=add_title(s,title)
    for p in tf.paragraphs:p.font.size=Pt(17.5 if len(title)>83 else 19)
    num=len(prs.slides)
    text(s,f'{num:02} / 14',9.08,.97,.65,.19,8,MUTED,space=0)
    text(s,source,.55,5.36,7.3,.19,7.5,MUTED,space=0)
    s.notes_slide.notes_text_frame.text=notes
    return s

def note(*keys, extra=''):
    return '\n'.join(SOURCES[k] for k in keys)+'\n'+extra

def block(s,y,heading,body,x=.5,w=9,size=16,hsize=17):
    # Preserve the project's title/body typography and spacing function.
    add_block(s,y,heading,TEXT_COLOR,body,width=w,left=x,title_size=hsize,body_size=size)

def table(s,rows,x,y,widths,rowheights,fontsize=14):
    sh=s.shapes.add_table(len(rows),len(rows[0]),Inches(x),Inches(y),Inches(sum(widths)),Inches(sum(rowheights)))
    tb=sh.table
    for j,w in enumerate(widths):tb.columns[j].width=Inches(w)
    for i,h in enumerate(rowheights):tb.rows[i].height=Inches(h)
    for i,row in enumerate(rows):
        for j,value in enumerate(row):
            c=tb.cell(i,j);c.text=str(value)
            c.margin_left=c.margin_right=Inches(.11);c.margin_top=c.margin_bottom=Inches(.035)
            c.vertical_anchor=MSO_ANCHOR.MIDDLE
            c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string('29271F' if i==0 else ('121212' if i%2 else '1A1A19'))
            for p in c.text_frame.paragraphs:
                p.font.name='Calibri';p.font.size=Pt(fontsize);p.font.bold=i==0;p.font.color.rgb=TEXT_COLOR if i==0 else GRAY_COLOR
            # Dark native table borders match the old theme.
            for tag in ['a:lnL','a:lnR','a:lnT','a:lnB']:
                c._tc.get_or_add_tcPr().append(parse_xml(f'<{tag} {nsdecls("a")} w="6000"><a:solidFill><a:srgbClr val="3A3423"/></a:solidFill></{tag}>'))
    return sh

def movie(s,filename,x=0,y=0,w=ds.SLIDE_W_IN):
    h=w*9/16
    m=s.shapes.add_movie(filename,Inches(x),Inches(y),Inches(w),Inches(h),poster_frame_image=filename.replace('.mp4','_poster.png'),mime_type='video/mp4')
    # python-pptx writes an empty relationship ID for a self-contained media
    # action. The relationship attribute is optional: retain the media action
    # while removing the dangling empty reference.
    for link in m._element.xpath('.//a:hlinkClick'):
        if link.get(qn('r:id'))=='':del link.attrib[qn('r:id')]
    _set_autoplay(s,m,ds.video_duration_ms(filename))
    # 1000 is one full playback in OOXML, see MS-OI29500 2.1.1157.
    nodes=s._element.xpath(f'./p:timing//p:video[p:cMediaNode/p:tgtEl/p:spTgt[@spid="{m.shape_id}"]]/p:cMediaNode/p:cTn')
    for node in nodes:
        node.set('repeatCount','1000');node.set('fill','hold');node.set('restart','never')
        node.set('dur',str(ds.video_duration_ms(filename)))
        node.getparent().set('showWhenStopped','1')
    for node in s._element.xpath('./p:timing//*'):
        for attr in ('autoRev','autoReverse','rewind','repeatDur'):
            node.attrib.pop(attr,None)
    return m

def format_math(tf):
    """Editable subscripts instead of literal Python-like underscores."""
    pattern=r"[A-Za-z]+[′']?_[A-Za-z]+"
    for p in tf.paragraphs:
        for old in list(p.runs):
            if not re.search(pattern,old.text):continue
            base_size=old.font.size or p.font.size or Pt(16)
            for part in re.split('('+pattern+')',old.text):
                if not part:continue
                pieces=[(part,False)]
                if re.fullmatch(pattern,part):
                    a,b=part.split('_');pieces=[(a,False),(b,True)]
                for value,sub in pieces:
                    run=p.add_run();run.text=value
                    if old._r.rPr is not None:run._r.insert(0,deepcopy(old._r.rPr))
                    if sub:
                        run.font.size=Pt(base_size.pt*.74)
                        run._r.get_or_add_rPr().set('baseline','-22000')
                    old._r.addprevious(run._r)
            p._p.remove(old._r)
