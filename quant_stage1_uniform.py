"""Render quant_stage1_uniform: forward only, followed by a 2.5-second hold."""
from review_animations import QA, prepare, render_one

if __name__ == '__main__':
    if not (QA / 'synthetic_data.npz').exists():
        prepare()
    render_one('quant_stage1_uniform')
