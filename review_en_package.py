"""Preserve Artifact Tool's editable content, add native OOXML video support.

Artifact Tool authors the slides. The narrow package pass reuses the proven
autoplay/media XML from the user's source and adds editable math subscripts.
It does not render slides or rasterize native content.
"""
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
import json
import re
from lxml import etree as E

ROOT=Path(__file__).resolve().parent;QA=ROOT/'review_build'/'en'
N={'p':'http://schemas.openxmlformats.org/presentationml/2006/main',
   'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
   'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
   'p14':'http://schemas.microsoft.com/office/powerpoint/2010/main',
   'rel':'http://schemas.openxmlformats.org/package/2006/relationships',
   'ct':'http://schemas.openxmlformats.org/package/2006/content-types'}
def q(prefix,name):return '{'+N[prefix]+'}'+name
def xml(node):return E.tostring(node,encoding='UTF-8',xml_declaration=True,standalone=True)

def math_runs(root):
    # Formatting-only transformation of text authored in JS.
    pattern=r"([A-Za-z]+[′']?|²)_([A-Za-z]+)"
    for r in list(root.findall('.//a:r',N)):
        node=r.find('a:t',N)
        if node is None or not re.search(pattern,node.text or ''):continue
        value=node.text;parent=r.getparent();index=parent.index(r)
        props=r.find('a:rPr',N)
        if props is None:
            props=E.Element(q('a','rPr'))
        default=r.getparent().find('a:pPr/a:defRPr',N)
        size=int(props.get('sz') or (default.get('sz') if default is not None else '1600'))
        parts=[];pos=0
        for match in re.finditer(pattern,value):
            parts.extend([(value[pos:match.start()],False),(match[1],False),(match[2],True)]);pos=match.end()
        parts.append((value[pos:],False))
        for val,sub in parts:
            if not val:continue
            nr=E.Element(q('a','r'));pr=deepcopy(props)
            if sub:
                pr.set('baseline','-22000');pr.set('sz',str(round(size*.74/50)*50))
            nr.append(pr);E.SubElement(nr,q('a','t')).text=val
            parent.insert(index,nr);index+=1
        parent.remove(r)

def build():
    source=ROOT/'OSCAR_KVarN_Technical_Review_RU_3.pptx';before=hashlib.sha256(source.read_bytes()).hexdigest()
    with ZipFile(QA/'english-native-draft.pptx') as z:files={n:z.read(n) for n in z.namelist()}
    with ZipFile(source) as z:reference=E.fromstring(z.read('ppt/slides/slide4.xml'))
    movie=reference.find('.//p:pic',N);timing=reference.find('p:timing',N)
    movies=json.loads((QA/'media-slides.json').read_text());manifest=[]
    for number,stem in movies.items():
        number=int(number);part=f'ppt/slides/slide{number}.xml';relpart=f'ppt/slides/_rels/slide{number}.xml.rels'
        slide=E.fromstring(files[part]);rels=E.fromstring(files[relpart]);tree=slide.find('p:cSld/p:spTree',N)
        pics=tree.findall('p:pic',N);assert len(pics)==1,(number,len(pics))
        old=pics[0];poster_rel=old.find('.//a:blip',N).get(q('r','embed'))
        # Refresh the poster bytes in case a scene changed after draft export.
        poster_target=next(r.get('Target') for r in rels if r.get('Id')==poster_rel)
        import posixpath
        poster_part=(poster_target.lstrip('/') if poster_target.startswith('/')
                     else posixpath.normpath(posixpath.join('ppt/slides',poster_target)))
        files[poster_part]=(ROOT/'review_en_assets'/f'{stem}_poster.png').read_bytes()
        pic=deepcopy(movie);pic.find('p:nvPicPr/p:cNvPr',N).set('id','2')
        pic.find('p:nvPicPr/p:cNvPr',N).set('name','Full-screen animation')
        pic.find('.//a:blip',N).set(q('r','embed'),poster_rel)
        for tag,rid,kind in [('a:videoFile','rIdENVideo','video'),('p14:media','rIdENMedia','media')]:
            el=pic.find('.//'+tag,N);el.set(q('r','link' if kind=='video' else 'embed'),rid)
            rel=E.SubElement(rels,q('rel','Relationship'));rel.set('Id',rid)
            rel.set('Type',('http://schemas.openxmlformats.org/officeDocument/2006/relationships/video' if kind=='video' else 'http://schemas.microsoft.com/office/2007/relationships/media'))
            rel.set('Target',f'../media/en_anim{number:02}.mp4')
        tree.replace(old,pic)
        for el in list(slide):
            if E.QName(el).localname in ('timing','transition'):slide.remove(el)
        t=deepcopy(timing);meta=json.loads((QA/f'{stem}.json').read_text());duration=str(round(meta['duration_s']*1000))
        for el in t.findall('.//p:cTn',N):
            if el.get('dur') and el.get('dur')!='indefinite':el.set('dur',duration)
            for attr in ['autoRev','autoReverse','rewind','repeatDur']:el.attrib.pop(attr,None)
        media=t.find('.//p:video/p:cMediaNode/p:cTn',N)
        # ST_TLTime stores repeat counts in thousandths. 1000 = one playback.
        media.set('repeatCount','1000');media.set('restart','never');media.set('fill','hold');media.set('dur',duration)
        slide.append(t);files[part]=xml(slide);files[relpart]=xml(rels)
        data=(ROOT/'review_en_assets'/f'{stem}.mp4').read_bytes();files[f'ppt/media/en_anim{number:02}.mp4']=data
        manifest.append({'slide':number,'stem':stem,'duration_ms':int(duration),'sha256':hashlib.sha256(data).hexdigest()})
    ct=E.fromstring(files['[Content_Types].xml'])
    if not any(n.get('Extension')=='mp4' for n in ct):
        E.SubElement(ct,q('ct','Default'),Extension='mp4',ContentType='video/mp4')
    files['[Content_Types].xml']=xml(ct)
    for name in list(files):
        if name.startswith('ppt/slides/slide') and name.endswith('.xml'):
            r=E.fromstring(files[name]);math_runs(r);files[name]=xml(r)
    # Replace inherited source metadata and spellchecking language.
    for name,data in list(files.items()):
        if name.endswith('.xml'):
            data=data.replace(b'ru-RU',b'en-US')
            files[name]=data
    out=QA/'english-media-candidate.pptx'
    with ZipFile(out,'w',ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before
    (QA/'package_manifest.json').write_text(json.dumps({'source_sha256':before,'source_preserved':True,'videos':manifest},indent=2))
    print(out)

if __name__=='__main__':build()
