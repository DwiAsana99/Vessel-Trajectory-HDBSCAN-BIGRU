import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
import sys
F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22)
def fix(src,dst):
    im=Image.open(src).convert('RGB'); a=np.array(im); H,W,_=a.shape
    dark=(a.max(2)<90); dark[45:]=False
    lab,n=ndi.label(dark,structure=np.ones((3,3)))
    boxes=[]
    for sl in ndi.find_objects(lab):
        h=sl[0].stop-sl[0].start; w=sl[1].stop-sl[1].start
        if 12<=h<=30 and 7<=w<=26: boxes.append((sl[1].start,sl[0].start,sl[1].stop,sl[0].stop))
    boxes.sort(); print(src,boxes)
    for x0,y0,x1,y1 in boxes: a[max(0,y0-2):y1+3,max(0,x0-2):x1+3]=255
    starts=[b[0] for b in boxes]; ends=starts[1:]+[W]
    pad=44; out=Image.new('RGB',(W,H+pad),'white'); out.paste(Image.fromarray(a),(0,0)); d=ImageDraw.Draw(out)
    for k,(s,e) in enumerate(zip(starts,ends)):
        t='(%s)'%'ABCDEF'[k]; tw=d.textlength(t,font=F); d.text(((s+e)/2-tw/2+ (0 if k else 15),H+8),t,fill='black',font=F)
    out.save(dst)
for f in ['fig03_single_trajectory','fig04_invalid_short','fig05_interpolation']:
    fix(f'/home/claude/rev/m9/word/media/{f}.png' if False else f'/home/claude/rev/m9/word/media/{f}.png',f'/home/claude/res/figs/{f}.png')
