"""Apply only the six animated-slide fixes, preserving the other eight slides."""
import argparse
import hashlib
import json
from pathlib import Path
from pptx import Presentation
from review_animations import ROOT,QA,SPECS
from review_media_layout import fullscreen_movie_slide,SCENE_NOTES

VIDEO_SLIDES={4:'quant_stage1_uniform',5:'quant_stage2_lloydmax',6:'quant_stage3_vq_packing',
              7:'oscar_spectral_vs_hadamard',8:'kvarn_temporal_scores',10:'pipeline_oscar_kvarn_vq'}

def update(source,output):
    source=Path(source).resolve();output=Path(output).resolve();assert source!=output
    report=json.loads((QA/'video_validation.json').read_text());assert report['passed']
    assert len(report['videos'])==6
    for entry in report['videos']:
        assert hashlib.sha256((ROOT/entry['file']).read_bytes()).hexdigest()==entry['sha256']
    original=hashlib.sha256(source.read_bytes()).hexdigest()
    deck=Presentation(source)
    assert len(deck.slides)==14 and deck.slide_width*9==deck.slide_height*16
    for sid,name in VIDEO_SLIDES.items():
        slide=deck.slides[sid-1]
        fullscreen_movie_slide(slide,deck,ROOT/(name+'.mp4'),sid)
        if sid in SCENE_NOTES:slide.notes_slide.notes_text_frame.text=SCENE_NOTES[sid]
    deck.save(output)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original
    (QA/'source_revision.json').write_text(json.dumps({'source':str(source),'source_sha256':original,
        'output':str(output),'modified_slides':list(VIDEO_SLIDES)},indent=2))
    print(f'Saved {output}; eight non-animated slides preserved')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default=str(ROOT/'OSCAR_KVarN_Technical_Review_RU.pptx'))
    ap.add_argument('--output',default=str(ROOT/'OSCAR_KVarN_Technical_Review_RU_3.pptx'))
    args=ap.parse_args();update(args.input,args.output)
