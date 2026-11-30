"""Compatibility entry point: forward-only animation with a final 2.5 s hold."""
from shutil import copy2
from review_animations import QA, prepare, render_one

if __name__ == '__main__':
    if not (QA / 'synthetic_data.npz').exists():
        prepare()
    render_one('quant_stage3_vq_packing')
    for extension in ['.mp4', '_poster.png']:
        copy2('quant_stage3_vq_packing' + extension, 'vector_quantization' + extension)
