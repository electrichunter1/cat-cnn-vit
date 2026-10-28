"""Draw the conceptual project poster; never imports or runs model code.

Uses ReportLab for a vector PDF. The PNG preview is rendered from that PDF with
Poppler. All coordinates below are in a 2400 x 1600 design space (top-left origin).
"""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, Color
import math

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / 'docs/pdf/cat_vision_architecture_poster.pdf'
FONTS = Path('/Users/maxnguyen/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/pdfjs-dist/standard_fonts')
for name, filename in [('Sans', 'LiberationSans-Regular.ttf'), ('Bold', 'LiberationSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / filename)))

W, H = 2400, 1600
TEAL = HexColor('#096A72')
DARK = HexColor('#064F56')
INK = HexColor('#183E45')
MUTED = HexColor('#49646B')
BORDER = HexColor('#B9CBD0')
PALE = HexColor('#EFF6F6')
WHITE = HexColor('#FFFFFF')
AMBER = HexColor('#8B5616')
AMBER_PALE = HexColor('#FFF4DF')
PDF.parent.mkdir(parents=True, exist_ok=True)
c = canvas.Canvas(str(PDF), pagesize=(W/2, H/2))
c.setTitle('Cat Vision Architecture: Data, Train, Validate, Test, Inference')
c.setAuthor('Prepared with Codex')
c.setSubject('Conceptual project map, September 30 2026; full training has not started')
c.scale(0.5, 0.5)


def rect(x, y, w, h, fill=WHITE, stroke=None, radius=0, line=2):
    c.setFillColor(fill)
    c.setStrokeColor(stroke or fill)
    c.setLineWidth(line)
    if radius:
        c.roundRect(x, H-y-h, w, h, radius, fill=1, stroke=bool(stroke))
    else:
        c.rect(x, H-y-h, w, h, fill=1, stroke=bool(stroke))


def text(x, y, value, size=24, font='Sans', color=INK, width=None, align='left'):
    # y is the top of the text line, making cards easy to align by their labels.
    if width is not None:
        assert pdfmetrics.stringWidth(value, font, size) <= width, (value, width)
    c.setFont(font, size)
    c.setFillColor(color)
    method = {'left':c.drawString, 'center':c.drawCentredString, 'right':c.drawRightString}[align]
    method(x, H-y-size*0.80, value)


def lines(x, y, values, size=24, leading=33, font='Sans', color=INK, width=None):
    for i, value in enumerate(values):
        text(x, y+i*leading, value, size, font, color, width)


def label(x, y, value):
    text(x, y, value, 20, 'Bold', TEAL)


def rule(x, y, w):
    c.setStrokeColor(BORDER)
    c.setLineWidth(1.5)
    c.line(x, H-y, x+w, H-y)


def card(x, y, w, h, number, title, subtitle=None):
    rect(x,y,w,h,WHITE,BORDER,28,4)
    rect(x+2,y+2,w-4,80,TEAL,None,25)
    rect(x+2,y+43,w-4,39,TEAL)
    text(x+25,y+24,number,28,'Bold',HexColor('#BFE1E3'))
    text(x+85,y+21,title,36,'Bold',WHITE,width=w-112)
    if subtitle:
        text(x+28,y+104,subtitle,24,'Bold',INK,width=w-56)


def arrow(points, color=DARK, width=4, dashed=False, head=13):
    c.saveState()
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(width)
    c.setLineJoin(1)
    c.setLineCap(1)
    if dashed:
        c.setDash(10,8)
    p=c.beginPath()
    p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:
        p.lineTo(x,H-y)
    c.drawPath(p)
    c.setDash()
    (x0,y0),(x1,y1)=points[-2:]
    angle=math.atan2(y1-y0,x1-x0)
    points2=[(x1,y1),
             (x1-head*math.cos(angle)+head*0.48*math.sin(angle),y1-head*math.sin(angle)-head*0.48*math.cos(angle)),
             (x1-head*math.cos(angle)-head*0.48*math.sin(angle),y1-head*math.sin(angle)+head*0.48*math.cos(angle))]
    p=c.beginPath()
    p.moveTo(points2[0][0],H-points2[0][1])
    for x,y in points2[1:]:p.lineTo(x,H-y)
    p.close()
    c.drawPath(p,fill=1,stroke=0)
    c.restoreState()


def file_strip(x, y, w, names, size=21):
    rect(x,y,w,52,PALE,None,10)
    text(x+16,y+15,'FILES',17,'Bold',TEAL)
    text(x+83,y+12,names,size,'Sans',INK,width=w-98)


def split_row(y, name, detail):
    rect(78,y,444,72,PALE,BORDER,13,1.5)
    text(94,y+12,name,24,'Bold',TEAL)
    text(94,y+42,detail,19,'Sans',MUTED,width=412)


# Title and an explicit distinction between the implemented workflow and results.
rect(0,0,W,H,WHITE)
text(50,43,'CAT VISION: FROM IMAGES TO PREDICTIONS',43,'Bold',DARK)
text(50,108,'One shared pipeline. Two alternative models. Follow the inputs, outputs and useful files.',25,'Sans',MUTED)
rect(1640,42,710,50,AMBER_PALE,None,12)
text(1995,56,'MODELS READY  /  FULL TRAINING NOT STARTED',21,'Bold',AMBER,align='center')

# Five bold stages. Data spans both rows because it supplies all three splits.
card(50,220,500,1240,'01','DATA')
card(630,220,910,640,'02','TRAIN')
card(1630,220,720,640,'03','VALIDATE')
card(630,1020,910,440,'04','TEST')
card(1630,1020,720,440,'05','INFERENCE')

# DATA: local sources, preparation, and the preserved official split boundaries.
label(78,329,'INPUT')
lines(78,362,['Photographs + official labels',
              'Cat = 1  /  not-cat = 0'],26,35,width=444)
text(78,443,'ImageLabels/  +  six ID lists',22,'Sans',MUTED,width=444)

rect(78,496,444,132,PALE,None,13)
text(96,514,'Download + verify cats',25,'Bold',DARK,width=408)
lines(96,552,['Check image identity and decoding.',
              'Keep existing labeled negatives.'],22,30,width=408)

rect(78,654,444,147,PALE,None,13)
text(96,672,'Prepare every image',25,'Bold',DARK,width=408)
text(96,710,'RGB  >  128 x 128  >  normalize',22,'Sans',INK,width=408)
lines(96,749,['Training only: random flips',
              'and mild color changes.'],21,27,width=408)

label(78,824,'OUTPUT: THREE SEPARATE SPLITS')
split_row(866,'TRAIN','Learn the weights')
split_row(962,'VALIDATION','Choose the best checkpoint')
split_row(1058,'TEST','Assess the final chosen model')

label(78,1161,'MODEL INPUT')
text(78,1194,'Images [B, 3, 128, 128]',25,'Bold',INK,width=444)
text(78,1229,'Labels [B]  |  B = batch size',22,'Sans',MUTED,width=444)
rule(78,1277,444)
label(78,1296,'USEFUL FILES')
lines(78,1330,['cat_data.py  -  shared image pipeline',
              'ImageLabels/prepare_cats.py',
              'ImageLabels/downloaded_images/'],20,29,width=444)
text(78,1431,'CSV labels + TXT lists define membership.',18,'Sans',MUTED,width=444)

# TRAIN: CNN and ViT are alternative routes to the same two-score output.
label(658,329,'INPUT')
text(749,326,'Training batches + random starting weights',27,'Bold',INK,width=765)
text(658,369,'Choose ONE architecture for each experiment',22,'Sans',MUTED,width=854)

rect(658,411,412,222,PALE,BORDER,16,1.5)
text(679,429,'CNN',31,'Bold',TEAL)
text(679,474,'Learn local visual patterns',24,'Bold',INK,width=370)
lines(679,516,['3 convolution + pooling blocks',
              '32 > 64 > 128 feature channels',
              'Average features > linear head'],21,31,width=370)
text(679,611,'cat_CNN.py  |  93,730 parameters',18,'Sans',MUTED,width=370)

rect(1100,411,412,222,PALE,BORDER,16,1.5)
text(1121,429,'ViT',31,'Bold',TEAL)
text(1121,474,'Relate patches with attention',24,'Bold',INK,width=370)
lines(1121,516,['64 patches, each 16 x 16 pixels',
               'Class token + position information',
               '4 attention blocks > linear head'],21,31,width=370)
text(1121,611,'cat_ViT.py  |  900,482 parameters',18,'Sans',MUTED,width=370)

arrow([(864,634),(864,653),(1085,653),(1085,669)],width=3,head=10)
arrow([(1306,634),(1306,653),(1085,653)],width=3,head=0)
rect(786,675,598,49,DARK,None,12)
text(1085,690,'OUTPUT: 2 raw scores per image [B, 2]',23,'Bold',WHITE,align='center')
text(1085,741,'Compare with labels  >  weighted loss  >  gradients  >  AdamW',23,'Bold',DARK,align='center')
text(1085,777,'ONLY THIS STAGE UPDATES WEIGHTS. Repeat over batches and epochs.',21,'Sans',MUTED,align='center')
file_strip(658,802,854,'train.py  +  cat_CNN.py  /  cat_ViT.py',22)

# VALIDATE: no gradient updates; the validation metric chooses a model snapshot.
label(1658,329,'INPUT')
lines(1658,365,['Current model + validation images',
                'Separate from the training images'],27,38,'Bold',INK,width=664)
rule(1658,457,664)
label(1658,481,'WHAT HAPPENS')
lines(1658,519,['Run predictions with no weight updates.',
                'Measure balanced accuracy after each epoch.',
                'Give cat and not-cat recall equal importance.'],24,40,width=664)
label(1658,662,'OUTPUT: KEEP THE BEST EPOCH')
rect(1658,698,664,81,DARK,None,14)
text(1990,713,'runs/<run>/best.pt',31,'Bold',WHITE,align='center')
text(1990,752,'Saved weights + model settings',21,'Sans',WHITE,align='center')
file_strip(1658,802,664,'train.py  +  runs/<run>/history.jsonl',21)

# TEST and INFERENCE receive the same selected checkpoint on independent paths.
label(658,1124,'INPUT')
text(749,1121,'Final best.pt + held-out test images',28,'Bold',INK,width=764)
label(658,1183,'WHAT HAPPENS')
text(658,1217,'Measure performance after model choices are finished.',26,'Sans',INK,width=854)
label(658,1272,'OUTPUT')
lines(658,1305,['Accuracy, balanced accuracy, precision, recall and F1',
                'Confusion matrix: correct vs. incorrect predictions'],24,34,width=854)
text(658,1384,'NO WEIGHT UPDATES  /  NO MODEL SELECTION HERE',20,'Bold',TEAL,width=854)
file_strip(658,1400,854,'evaluate.py --split test',22)

label(1658,1124,'INPUT')
text(1749,1121,'best.pt + one new photograph',27,'Bold',INK,width=573)
label(1658,1183,'WHAT HAPPENS')
text(1658,1217,'Same resize / normalization > model > softmax',25,'Sans',INK,width=664)
label(1658,1272,'OUTPUT')
text(1658,1308,'CAT or NOT-CAT + two scores',31,'Bold',DARK,width=664)
text(1658,1355,'Scores are not calibrated confidence estimates.',22,'Sans',MUTED,width=664)
file_strip(1658,1400,664,'predict.py',23)

# Route image streams outside cards; dashed lines carry data, solid lines carry
# current or selected model weights. Labels make the difference explicit.
arrow([(522,902),(591,902),(591,344),(630,344)],TEAL,3,True,12)
arrow([(522,998),(568,998),(568,180),(1990,180),(1990,220)],TEAL,3,True,12)
rect(905,160,352,38,WHITE)
text(1081,167,'validation images',23,'Bold',TEAL,align='center')
arrow([(522,1094),(591,1094),(591,1140),(630,1140)],TEAL,3,True,12)

arrow([(1540,525),(1630,525)],DARK,5,False,16)
text(1585,470,'current',18,'Bold',DARK,align='center')
text(1585,494,'weights',18,'Bold',DARK,align='center')

arrow([(1990,860),(1990,944),(1085,944),(1085,1020)],DARK,5,False,17)
arrow([(1990,944),(1990,1020)],DARK,5,False,17)
rect(1320,910,420,57,WHITE)
text(1530,918,'SELECTED CHECKPOINT',25,'Bold',DARK,align='center')
text(1530,951,'Same saved model, two different uses',21,'Sans',MUTED,align='center')
rect(2110,912,240,65,PALE,BORDER,12,1.5)
text(2230,934,'Your new photo',23,'Bold',TEAL,align='center')
arrow([(2230,977),(2230,1020)],TEAL,3,True,12)

# Supporting infrastructure and honest status stay outside the main learning flow.
rect(50,1492,2300,67,PALE,None,14)
text(74,1510,'ENVIRONMENT',21,'Bold',TEAL)
text(258,1510,'.venv + PyTorch  |  CPU / Apple MPS / CUDA',23,'Sans',INK)
text(1036,1510,'RUN RECORDS',21,'Bold',TEAL)
text(1221,1510,'runs/<run>/  -  config.json, image manifests, history.jsonl, best.pt, last.pt',22,'Sans',INK,width=1098)
text(50,1572,'Data snapshot: 57,622 usable labeled images; 6,939 training cats still unresolved. Full training and final test scoring have not run.',20,'Sans',MUTED,width=2100)
text(2350,1572,'30 SEP 2026',19,'Bold',MUTED,align='right')

c.showPage()
c.save()
print(PDF)
