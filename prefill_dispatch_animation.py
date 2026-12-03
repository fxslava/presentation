"""Deterministic 1080p animation: chunked vs serialized KV-page dispatch.

Run python prefill_dispatch_animation.py --preview before --render.
The 4x timeline is an illustrative dispatch-path comparison, not measured TTFT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output'
QA = ROOT / 'probation_build' / 'prefill_animation_qa'
ASSETS = ROOT / 'prefill_dispatch_assets'
W, H, FPS, DURATION = 1920, 1080, 30, 36.5
FRAME_COUNT = round(FPS * DURATION)
CYCLE, LAUNCH = 2.1, 0.65
UNIT, BAR_X = 280, 600
GREEN, RED = '#00875A', '#C7000B'
DARK, MUTED, BORDER = '#1F2937', '#606976', '#D9DEE5'
PANEL, LIGHT, LAUNCH_COLOR = '#F7F9FC', '#F2F4F7', '#64748B'
FONT = Path('C:/Windows/Fonts/arial.ttf')
BOLD = Path('C:/Windows/Fonts/arialbd.ttf')
LOGO = Image.open(ASSETS / 'huawei_logo.png').convert('RGBA')


def clamp(x, low=0.0, high=1.0):
    return max(low, min(high, x))


def smooth(x):
    x = clamp(x)
    return x*x*(3-2*x)


def rgb(color):
    return tuple(int(color[i:i+2], 16) for i in (1, 3, 5))


def tint(color, amount=.12):
    return tuple(round(255*(1-amount)+v*amount) for v in rgb(color))


@lru_cache(maxsize=60)
def font(size, bold=False):
    return ImageFont.truetype(str(BOLD if bold else FONT), round(size))


def text(im, value, x, y, size=24, color=DARK, bold=False, max_width=None,
         align='left', spacing=5):
    draw = ImageDraw.Draw(im)
    f = font(size, bold)
    lines = []
    for raw in str(value).split('\n'):
        if max_width is None:
            lines.append(raw)
            continue
        line = ''
        for word in raw.split():
            candidate = word if not line else line+' '+word
            if line and draw.textlength(candidate, font=f) > max_width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    advance = round(size*1.17)+spacing
    for i, line in enumerate(lines):
        width = draw.textlength(line, font=f)
        xx = x if align == 'left' else x-width/2 if align == 'center' else x-width
        draw.text((xx, y+i*advance), line, font=f, fill=color)
    return y+len(lines)*advance


def rounded(im, bounds, fill, outline=None, radius=18, width=1):
    ImageDraw.Draw(im).rounded_rectangle(bounds, radius=radius, fill=fill,
                                        outline=outline, width=width)


def line(im, points, color=BORDER, width=2):
    ImageDraw.Draw(im).line(points, fill=color, width=width)


def arrow(im, x1, y1, x2, y2, color=MUTED, width=4, head=14):
    draw = ImageDraw.Draw(im)
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    a = math.atan2(y2-y1, x2-x1)
    p1 = (x2-head*math.cos(a-.45), y2-head*math.sin(a-.45))
    p2 = (x2-head*math.cos(a+.45), y2-head*math.sin(a+.45))
    draw.polygon([(x2, y2), p1, p2], fill=color)


def chip(im, x, y, label):
    rounded(im, (x, y, x+55, y+45), '#FFFFFF', BORDER, 8, 2)
    for k in range(3):
        q = 12+k*15
        line(im, (x+q, y-6, x+q, y), MUTED)
        line(im, (x+q, y+45, x+q, y+51), MUTED)
    text(im, label, x+27, y+12, 14, MUTED, True, align='center')


def header(im, number, name, color):
    text(im, 'Prefill Dispatch Efficiency', 80, 48, 48, DARK, True)
    text(im, f'{number:02} / 03', 1840, 67, 22, MUTED, align='right')
    line(im, (80, 126, 158, 126), color, 5)
    text(im, name, 80, 146, 34, color, True)
    text(im, '512 input tokens. 4 physical KV pages. 128 tokens per page.',
         80, 195, 24, MUTED)


def footer(im):
    line(im, (80, 1018, 1840, 1018), BORDER, 1)
    text(im, 'Schematic cache-update stage. The 4× ratio describes the dispatch path, not necessarily total model TTFT.',
         80, 1039, 15, MUTED)
    logo = LOGO.resize((190, 43), Image.Resampling.LANCZOS)
    im.alpha_composite(logo, (1650, 1030))


def prompt(im, color, u=0):
    rounded(im, (110, 329, 420, 703), '#FFFFFF', BORDER, 16, 2)
    text(im, 'Input Prompt', 130, 348, 25, DARK, True)
    text(im, '512', 130, 394, 49, DARK, True)
    text(im, 'tokens', 231, 414, 24, MUTED)
    draw = ImageDraw.Draw(im)
    # Exactly 512 visible token glyphs, four consecutive 128-token bands.
    for i in range(512):
        r, c = divmod(i, 32)
        x, y = 133+c*8, 483+r*9
        fill = tint(color, .53) if i < 512*u else ['#BEC7D3', '#CFD6E0'][r//4 % 2]
        draw.rounded_rectangle((x, y, x+5, y+5), 1, fill=fill)
    text(im, '4 groups × 128 tokens', 133, 652, 19, MUTED)


PAGE_POS = [(1095, 379), (1460, 379), (1095, 550), (1460, 550)]


def page(im, index, progress, color, active=False, t=0):
    x, y = PAGE_POS[index]
    complete = progress >= 1-1e-8
    edge = color if progress > 0 or active else BORDER
    fill = color if complete else tint(color, .07) if active else '#FFFFFF'
    if active:
        glow = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        opacity = round(26+16*math.sin(t*8))
        gd.rounded_rectangle((x-8, y-8, x+353, y+145), 20,
                             fill=(*rgb(color), opacity))
        im.alpha_composite(glow)
    rounded(im, (x, y, x+345, y+137), fill, edge, 14, 3 if active else 2)
    ink = '#FFFFFF' if complete else DARK
    text(im, f'KV Page {index+1}', x+19, y+13, 24, ink, True)
    text(im, '128 tokens', x+326, y+18, 18,
         '#FFFFFF' if complete else MUTED, align='right')
    draw = ImageDraw.Draw(im)
    for k in range(128):
        r, c = divmod(k, 16)
        px, py = x+22+c*19, y+53+r*9
        dot = '#FFFFFF' if complete else color if k < round(128*progress) else '#E1E6EC'
        draw.rounded_rectangle((px, py, px+7, py+5), 1, fill=dot)


def request(im, x, y, title, detail, color, big=False, opacity=1, moving=False):
    width, height = 260, 108 if big else 62
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    rounded(layer, (round(x), round(y), round(x+width), round(y+height)),
            color if moving or big else tint(color, .10), color, 13, 2)
    ink = '#FFFFFF' if moving or big else color
    text(layer, title, x+16, y+12, 23 if big else 21, ink, True)
    text(layer, detail, x+16, y+(48 if big else 37), 23 if big else 16, ink)
    if big:
        text(layer, '1 launch', x+16, y+79, 17, '#FFFFFF')
    if opacity < 1:
        layer.putalpha(layer.getchannel('A').point(lambda a: round(a*opacity)))
    im.alpha_composite(layer)


def dispatch_flight(im, t, start, x0, y0, color, page_index=None):
    q = (t-start)/LAUNCH
    if not 0 <= q < 1:
        return
    u = smooth(q)
    x = x0+(1080-x0)*u
    y = y0+(449-y0)*u
    alpha = 1-smooth((q-.73)/.27)
    request(im, x, y,
            'Chunked Prefill' if page_index is None else f'Prefill Page {page_index+1}',
            '512 tokens' if page_index is None else '128 tokens',
            color, big=page_index is None, opacity=alpha, moving=True)


def bar(im, y, units, progress, color, label, end_label=True):
    text(im, label, 80, y+10, 26, color, True)
    draw = ImageDraw.Draw(im)
    for i in range(units):
        xx = BAR_X+i*UNIT
        rounded(im, (xx, y, xx+UNIT, y+54), '#E9EDF2', None, 7)
        part = clamp(progress-i)
        overhead = UNIT*(LAUNCH/CYCLE)
        # Fixed normalized L / E split, one interval per dispatch.
        if part > 0:
            amount = part*UNIT
            draw.rectangle((xx, y, xx+min(amount, overhead), y+54), fill=LAUNCH_COLOR)
            if amount > overhead:
                draw.rectangle((xx+overhead, y, xx+amount, y+54), fill=color)
        if part >= LAUNCH/CYCLE:
            text(im, 'Launch', xx+overhead/2, y+17, 16, '#FFFFFF', align='center')
        if part > .88:
            text(im, 'Epilogue', xx+overhead+(UNIT-overhead)/2, y+15, 20,
                 '#FFFFFF', align='center')
        draw.rectangle((xx, y, xx+UNIT, y+54), outline='#FFFFFF', width=2)
    if end_label:
        text(im, f'{units}×', BAR_X+units*UNIT+20, y+8, 31, color, True)


def main_scene(t, optimized):
    im = Image.new('RGBA', (W, H), '#FFFFFF')
    color = GREEN if optimized else RED
    name = 'Chunked prefill via scatter/decode' if optimized else 'Naive sequential page calls'
    header(im, 1 if optimized else 2, name, color)
    rounded(im, (80, 245, 760, 744), PANEL, BORDER, 20, 2)
    rounded(im, (1060, 245, 1840, 744), PANEL, BORDER, 20, 2)
    text(im, 'Host / CPU', 110, 267, 32, DARK, True)
    text(im, 'Device / Ascend NPU', 1090, 267, 32, DARK, True)
    chip(im, 684, 265, 'CPU')
    chip(im, 1760, 265, 'NPU')
    text(im, 'Physical KV-cache blocks', 1094, 328, 23, MUTED)
    for yy in range(330, 720, 19):
        line(im, (910, yy, 910, yy+9), '#C8D0DB', 2)
    text(im, 'Host / device', 910, 283, 17, MUTED, align='center')
    text(im, 'boundary', 910, 306, 17, MUTED, align='center')
    arrow(im, 790, 491, 1032, 491, '#B3BDC9', 3)
    start = 4 if optimized else 14
    n = 1 if optimized else 4
    u = clamp((t-start)/CYCLE, 0, n)
    prompt(im, color, u/n)
    if optimized:
        if 3 <= t < start:
            request(im, 456, 430, 'Chunked Prefill', '512 tokens', GREEN, big=True)
        dispatch_flight(im, t, start, 456, 430, GREEN)
        p = clamp((t-start-LAUNCH)/(CYCLE-LAUNCH))
        for i in range(4):
            page(im, i, p, GREEN, active=0 < p < 1, t=t)
        if t < start:
            caption = 'Host sends ONE cache-update kernel launch for the entire 512-token chunk.'
        elif t < start+LAUNCH:
            caption = 'One chunked request crosses the host–device boundary.'
        elif p < 1:
            caption = 'The NPU updates all 4 pages in one parallel execution wave.'
        else:
            caption = 'Result: one launch and one epilogue wave contribute to TTFT.'
        status = '1 launch completed. 4 / 4 pages ready.' if p == 1 else 'One work wave spans all physical pages.'
        formula = 'TTFT = T_base + (Launch + E_wave)'
    else:
        for i in range(4):
            y0, st = 351+i*76, start+i*CYCLE
            if t < st:
                request(im, 456, y0, f'Prefill Page {i+1}', '128 tokens', RED)
            dispatch_flight(im, t, st, 456, y0, RED, i)
            p = clamp((t-st-LAUNCH)/(CYCLE-LAUNCH))
            page(im, i, p, RED, active=0 < p < 1, t=t)
        complete = int(clamp((t-start)/CYCLE, 0, 4))
        current = min(4, complete+1)
        if t < start:
            caption = 'Host queues FOUR page-sized requests and dispatches them sequentially.'
        elif complete < 4:
            caption = f'Call {current}: only KV Page {current} is updated before the next request can start.'
        else:
            caption = 'Result: launch and epilogue costs repeat across all 4 sequential calls.'
        status = f'{complete} / 4 calls completed. {complete} / 4 pages ready.'
        formula = 'TTFT = T_base + 4 × (Launch + E_page)'
    text(im, status, 1095, 714, 18, color, True)
    text(im, caption, 80, 781, 28, DARK, True, max_width=1760)
    text(im, 'Normalized cache-update path (illustrative equal-duration units)',
         600, 843, 21, MUTED)
    bar(im, 883, n, u, color, 'Chunked' if optimized else 'Page-by-page')
    text(im, formula, 600, 958, 25, DARK)
    if t >= start+n*CYCLE:
        # A short data-out pulse after completion, without changing the final comparison.
        for k in range(3):
            q = ((t*.85+k/3) % 1)
            xx = 1817+q*75
            ImageDraw.Draw(im).ellipse((xx, 512, xx+7, 519), fill=color)
    footer(im)
    return im


def comparison_panel(im, x, optimized):
    color = GREEN if optimized else RED
    rounded(im, (x, 255, x+840, 691), PANEL, BORDER, 20, 2)
    text(im, 'Chunked Prefill' if optimized else 'Page-by-page', x+32, 277, 34, color, True)
    text(im, '1 launch for 512 tokens' if optimized else '4 serialized launches of 128 tokens',
         x+32, 331, 23, MUTED)
    if optimized:
        rounded(im, (x+32, 386, x+420, 450), color, None, 12)
        text(im, 'One chunked request', x+52, 403, 25, '#FFFFFF', True)
    else:
        for i in range(4):
            xx = x+32+i*195
            rounded(im, (xx, 386, xx+178, 450), color, None, 12)
            text(im, f'Page {i+1}', xx+89, 403, 25, '#FFFFFF', True, align='center')
    text(im, 'Host / CPU', x+32, 469, 18, MUTED)
    arrow(im, x+290, 483, x+540, 483, color, 3)
    text(im, 'NPU / KV cache', x+594, 469, 18, MUTED)
    for i in range(4):
        xx = x+32+i*195
        rounded(im, (xx, 520, xx+178, 606), color, None, 13)
        text(im, f'KV {i+1}', xx+89, 531, 24, '#FFFFFF', True, align='center')
        text(im, '128 tokens', xx+89, 566, 18, '#FFFFFF', align='center')
    formula = 'T_base + (L + E_wave)' if optimized else 'T_base + 4 × (L + E_page)'
    text(im, formula, x+32, 638, 23, DARK)


def compare_scene(t):
    im = Image.new('RGBA', (W, H), '#FFFFFF')
    header(im, 3, 'One chunked dispatch vs four page calls', RED)
    comparison_panel(im, 80, True)
    comparison_panel(im, 1000, False)
    text(im, 'Same token volume. Fewer launches and more exposed page-level parallelism.',
         80, 716, 25, DARK)
    text(im, 'Normalized dispatch path', 600, 757, 20, MUTED)
    progress = smooth((t-28.0)/4.0)
    bar(im, 790, 1, progress, GREEN, 'Chunked (1 launch)')
    bar(im, 874, 4, progress*4, RED, 'Sequential (4 launches)')
    if t >= 32:
        text(im, 'Naive page calls multiply kernel-launch and epilogue costs by the number of pages.',
             80, 955, 27, DARK, True)
        text(im, 'This repeated dispatch path can cause substantial TTFT regression.',
             80, 991, 21, MUTED)
    footer(im)
    return im


@lru_cache(maxsize=4)
def transition_still(which):
    return main_scene(11.45, True) if which == 'green' else main_scene(25.95, False)


def render_frame(t):
    t = min(t, 34.0)  # Exact 2.5-second still hold at the end.
    if t < 11.5:
        im = main_scene(t, True)
        if t < .7:
            im = Image.blend(Image.new('RGBA', (W, H), '#FFFFFF'), im, smooth(t/.7))
    elif t < 26:
        im = main_scene(t, False)
        if t < 12.2:
            im = Image.blend(transition_still('green'), im, smooth((t-11.5)/.7))
    else:
        im = compare_scene(t)
        if t < 27:
            im = Image.blend(transition_still('red'), im, smooth(t-26))
    return im.convert('RGB')


def semantic_state(t):
    if t < 11.5:
        p = clamp((t-4-LAUNCH)/(CYCLE-LAUNCH))
        return {'phase':'chunked','launches':1 if t >= 4 else 0,
                'pages':[p]*4,'normalized_dispatch_units':clamp((t-4)/CYCLE)}
    if t < 26:
        return {'phase':'sequential','launches':sum(t >= 14+i*CYCLE for i in range(4)),
                'pages':[clamp((t-14-i*CYCLE-LAUNCH)/(CYCLE-LAUNCH)) for i in range(4)],
                'normalized_dispatch_units':clamp((t-14)/CYCLE,0,4)}
    return {'phase':'comparison','launches':[1,4],'pages':[1]*4,
            'normalized_dispatch_units':[1,4]}


def previews():
    QA.mkdir(parents=True, exist_ok=True)
    for t, name in [(2,'initial'), (4.35,'chunk_launch'), (5.3,'parallel_wave'),
                    (8,'chunk_complete'), (13,'queued_pages'), (15.2,'serial_page1'),
                    (19.4,'serial_page3'), (24,'serial_complete'), (35,'comparison')]:
        render_frame(t).save(QA/f'{name}.png')
    render_frame(35).save(OUT/'prefill_dispatch_efficiency_poster.png')


def encode():
    video = OUT/'prefill_dispatch_efficiency.mp4'
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg,'-y','-hide_banner','-loglevel','error','-f','rawvideo',
           '-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
           '-an','-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p',
           '-profile:v','high','-movflags','+faststart','-threads','4',
           '-metadata','title=Prefill Dispatch Efficiency: Chunking vs Page-by-Page',
           '-metadata','comment=Illustrative KV-cache update dispatch schedule; not measured TTFT.',
           str(video)]
    log = QA/'encode.log'
    with log.open('wb') as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
        try:
            for i in range(FRAME_COUNT):
                proc.stdin.write(render_frame(i/FPS).tobytes())
                if i % (FPS*5) == 0:
                    print(f'Rendering {i/FPS:.0f}/{DURATION:.1f} seconds', flush=True)
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(log.read_text())
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    manifest = {
        'width':W,'height':H,'fps':FPS,'frames':FRAME_COUNT,'duration_seconds':DURATION,
        'final_static_hold_seconds':2.5,'audio':False,'codec':'H.264 / yuv420p',
        'token_count':512,'kv_pages':4,'page_size_tokens':128,
        'chunked_launches':1,'serialized_launches':4,
        'normalized_bar_widths_px':[UNIT,4*UNIT],
        'scope':'Illustrative cache-update operator. Equal-duration dispatch units and sufficient page parallelism are assumed. Total model TTFT need not scale 4x.',
        'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),
        'checkpoints':{str(t):semantic_state(t) for t in (2,5.3,8,13,15.2,19.4,24,35)}
    }
    (QA/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Saved {video} ({video.stat().st_size/1e6:.2f} MB)', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--render',action='store_true')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    QA.mkdir(parents=True,exist_ok=True)
    if args.preview or args.render:
        previews()
    if args.render:
        encode()


if __name__ == '__main__':
    main()
