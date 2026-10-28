"""Prepare a new weekly section while restoring the previous week's slides.

The presentation stays editable: cards, tables and explanations are native
Slides objects. Only the measured-results plot is rendered as an image.
"""
import copy
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import PercentFormatter, FixedLocator, FixedFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PREVIOUS = HERE.parent / 'evaluation_update_20261014'
original = json.loads((PREVIOUS / 'presentation.json').read_text())
current = json.loads((PREVIOUS / 'raw-output.json').read_text())['structuredContent']
original_slides = {s['objectId']: s for s in original['slides']}
current_slides = {s['objectId']: s for s in current['slides']}
rows = list(csv.DictReader((ROOT / 'reports/cnn_vs_vit_100000_20261013/scaling_results.csv').open()))
new_ids = ['max_20261014_1', 'max_20261014_2', 'max_20261014_3']
sources = ['max_20261007_2', 'max_20261007_3', 'max_20261007_3']
requests, expected, maps = [], {}, {}
INK = {'red': .14509805, 'green': .19607843, 'blue': .23137255}
TEAL = {'red': 0, 'green': .48, 'blue': .50}
PURPLE = {'red': .46, 'green': .32, 'blue': .68}
NAVY = {'red': .09, 'green': .184, 'blue': .263}

def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def text_value(elements):
    return ''.join(e.get('textRun', {}).get('content', '') for e in elements).rstrip('\n')

def plain_text(obj, value, *, cell=None, size=13, color=INK, bold=False, align='START', kicker=None):
    """Explicitly reconstruct the text styles and optional bold leading label."""
    loc = {'cellLocation': {'rowIndex': cell[0], 'columnIndex': cell[1]}} if cell else {}
    expected[obj + (f':{cell[0]},{cell[1]}' if cell else '')] = value
    requests.extend([
        {'deleteText': {'objectId': obj, **loc, 'textRange': {'type': 'ALL'}}},
        {'insertText': {'objectId': obj, **loc, 'text': value, 'insertionIndex': 0}},
    ])
    spans = [(0, len(value), bold)]
    if kicker:
        assert value.startswith(kicker)
        spans = [(0, len(kicker), True), (len(kicker), len(value), False)]
    for start, end, b in spans:
        if start == end: continue
        style = {'fontFamily': 'Georgia', 'weightedFontFamily': {'fontFamily': 'Georgia', 'weight': 700 if b else 400},
                 'fontSize': {'magnitude': size, 'unit': 'PT'}, 'bold': b, 'italic': False,
                 'underline': False, 'foregroundColor': {'opaqueColor': {'rgbColor': color}}}
        requests.append({'updateTextStyle': {'objectId': obj, **loc,
            'textRange': {'type': 'FIXED_RANGE', 'startIndex': start, 'endIndex': end},
            'style': style, 'fields': ','.join(style) + ',link'}})
    if value:
        requests.append({'updateParagraphStyle': {'objectId': obj, **loc,
            'textRange': {'type': 'ALL'}, 'style': {'alignment': align, 'lineSpacing': 100,
            'spaceAbove': {'magnitude': 0, 'unit': 'PT'}, 'spaceBelow': {'magnitude': 0, 'unit': 'PT'}},
            'fields': 'alignment,lineSpacing,spaceAbove,spaceBelow'}})

def geometry(obj, exemplar, x, y, w, h):
    size = exemplar['size']
    requests.append({'updatePageElementTransform': {'objectId': obj, 'applyMode': 'ABSOLUTE',
        'transform': {'scaleX': w * 12700 / size['width']['magnitude'],
                      'scaleY': h * 12700 / size['height']['magnitude'],
                      'shearX': 0, 'shearY': 0, 'translateX': x * 12700, 'translateY': y * 12700, 'unit': 'EMU'}}})

def restore_text(obj, elements, cell=None):
    """Restore original runs instead of flattening the earlier week's typography."""
    value = text_value(elements)
    loc = {'cellLocation': {'rowIndex': cell[0], 'columnIndex': cell[1]}} if cell else {}
    expected[obj + (f':{cell[0]},{cell[1]}' if cell else '')] = value
    requests.extend([{'deleteText': {'objectId': obj, **loc, 'textRange': {'type': 'ALL'}}},
                     {'insertText': {'objectId': obj, **loc, 'text': value, 'insertionIndex': 0}}])
    position = 0
    for e in elements:
        if 'textRun' not in e: continue
        run = e['textRun']
        end = min(position + len(run['content']), len(value))
        style = copy.deepcopy(run.get('style', {}))
        if style and end > position:
            requests.append({'updateTextStyle': {'objectId': obj, **loc,
                'textRange': {'type': 'FIXED_RANGE', 'startIndex': position, 'endIndex': end},
                'style': style, 'fields': ','.join(style)}})
        position += len(run['content'])
    for e in elements:
        if 'paragraphMarker' not in e: continue
        style = {k: v for k, v in e['paragraphMarker'].get('style', {}).items() if k != 'spacingMode'}
        start, end = e.get('startIndex', 0), min(e['endIndex'], len(value))
        if style and end > start:
            requests.append({'updateParagraphStyle': {'objectId': obj, **loc,
                'textRange': {'type': 'FIXED_RANGE', 'startIndex': start, 'endIndex': end},
                'style': style, 'fields': ','.join(style)}})

# Map every existing native object before duplication. No source slide has media
# beyond its editable table/cards; the new chart receives its own explicit slot.
duplicates = []
for old_id, new_id in zip(sources, new_ids):
    mapping = {old_id: new_id}
    mapping.update({e['objectId']: e['objectId'].replace(old_id, new_id) for e in current_slides[old_id]['pageElements']})
    maps[new_id] = mapping
    duplicates.append({'duplicateObject': {'objectId': old_id, 'objectIds': mapping}})
dump('duplicate-requests.json', duplicates)

# Restore only objects changed in the preceding turn; all other source content
# remains untouched. Reconstruct original notes, styles, and table dimensions.
changed = json.loads((PREVIOUS / 'expected-text.json').read_text())
original_objects = {}
for slide in original['slides']:
    for e in slide.get('pageElements', []): original_objects[e['objectId']] = e
    for e in slide.get('slideProperties', {}).get('notesPage', {}).get('pageElements', []): original_objects[e['objectId']] = e
for key in changed:
    obj, *cell_key = key.split(':')
    cell = tuple(map(int, cell_key[0].split(','))) if cell_key else None
    e = original_objects[obj]
    text = e['table']['tableRows'][cell[0]]['tableCells'][cell[1]]['text'] if cell else e['shape']['text']
    restore_text(obj, text['textElements'], cell)
for suffix in ['body', 'val_label', 'val']:
    obj = 'max_20261007_2_' + suffix
    requests.append({'updatePageElementTransform': {'objectId': obj, 'applyMode': 'ABSOLUTE', 'transform': original_objects[obj]['transform']}})
for i, col in enumerate(original_objects['max_20261007_2_table']['table']['tableColumns']):
    requests.append({'updateTableColumnProperties': {'objectId': 'max_20261007_2_table', 'columnIndices': [i],
        'tableColumnProperties': {'columnWidth': col['columnWidth']}, 'fields': 'columnWidth'}})

def prepare_slide(new_id, source_id):
    elements = {e['objectId'].replace(source_id, new_id): e for e in current_slides[source_id]['pageElements']}
    def set_box(suffix, text, x, y, w, h, **style):
        obj = new_id + '_' + suffix
        plain_text(obj, text, **style)
        geometry(obj, elements[obj], x, y, w, h)
    def delete(suffix):
        requests.append({'deleteObject': {'objectId': new_id + '_' + suffix}})
    return elements, set_box, delete

# Slide 11: the new week's experimental scope, counts, and shared evaluation.
s = new_ids[0]
els, box, delete = prepare_slide(s, sources[0])
box('title', 'Buzz: This week, scale up the data', 32, 18, 656, 42, size=28)
box('subtitle', 'October 14, 2026  |  From a 100-image pilot to four paired CNN / ViT experiments', 32, 61, 656, 26, size=13)
box('train_label', 'Four fixed training sets — both models use the same images at each size', 32, 88, 656, 24, size=13, bold=True, color=TEAL)
card_ids = ['flow_predict', 'flow_loss', 'flow_backprop', 'flow_adamw']
for i, (suffix, number, label) in enumerate(zip(card_ids, ['100', '1,000', '10,000', '100,000'], ['Last week', 'New this week', 'New this week', 'New this week'])):
    box(suffix, f'{number} images\n{label}', 32 + 167*i, 115, 155, 56, size=16, align='CENTER')
for suffix in ['flow_arrow_0', 'flow_arrow_1', 'flow_arrow_2', 'flow_arrow_3', 'flow_new_weights', 'compute']:
    delete(suffix)
box('update_note', 'Fresh weights for every run; same architectures, 10 epochs, AdamW, and batch size 20.', 32, 176, 656, 24, size=12.5)
box('compute_label', 'Unique images and training work', 32, 204, 320, 24, size=13, bold=True, color=TEAL)
table_id = s + '_table'
requests.append({'insertTableRows': {'tableObjectId': table_id, 'cellLocation': {'rowIndex': 3}, 'insertBelow': True, 'number': 1}})
table_data = [['Images', 'Cats', 'Non-cats', 'Updates'], ['100', '50', '50', '50'], ['1,000', '500', '500', '500'],
              ['10,000', '5,000', '5,000', '5,000'], ['100,000', '49,808', '50,192', '50,000']]
for r, vals in enumerate(table_data):
    for c, value in enumerate(vals):
        plain_text(table_id, value, cell=(r,c), size=12.5, bold=(r==0 or c==0), align='CENTER',
                   color={'red': 1, 'green': 1, 'blue': 1} if r==0 else INK)
        fill = NAVY if r==0 else ({'red': .93, 'green': .97, 'blue': .96} if r==4 else {'red': .95, 'green': .96, 'blue': .97})
        requests.append({'updateTableCellProperties': {'objectId': table_id,
            'tableRange': {'location': {'rowIndex': r, 'columnIndex': c}, 'rowSpan': 1, 'columnSpan': 1},
            'tableCellProperties': {'tableCellBackgroundFill': {'solidFill': {'color': {'rgbColor': fill}, 'alpha': 1}}, 'contentAlignment': 'MIDDLE'},
            'fields': 'tableCellBackgroundFill,contentAlignment'}})
requests.append({'updateTableRowProperties': {'objectId': table_id, 'rowIndices': list(range(5)),
    'tableRowProperties': {'minRowHeight': {'magnitude': 26, 'unit': 'PT'}}, 'fields': 'minRowHeight'}})
for c, width in enumerate([82, 74, 80, 84]):
    requests.append({'updateTableColumnProperties': {'objectId': table_id, 'columnIndices': [c],
        'tableColumnProperties': {'columnWidth': {'magnitude': width, 'unit': 'PT'}}, 'fields': 'columnWidth'}})
requests.append({'updatePageElementTransform': {'objectId': table_id, 'applyMode': 'ABSOLUTE',
    'transform': {'scaleX': 1, 'scaleY': 1, 'translateX': 36*12700, 'translateY': 232*12700, 'unit': 'EMU'}}})
box('timing', 'Updates per model = (images ÷ 20) × 10 epochs.', 32, 370, 324, 25, size=11)
box('epoch_label', 'Same validation and test images', 366, 204, 322, 24, size=13, bold=True, color=TEAL)
box('body', '416 validation images choose the best epoch.\n1,232 separate test images score that model.\nNeither set supplies training weight updates.', 366, 230, 322, 60, size=13)
box('val_label', 'Why we stopped at 100,000', 366, 294, 322, 24, size=13, bold=True, color=TEAL)
box('val', 'The source has 482,782 explicitly labeled\ntraining IDs, and some photos are unavailable.\nOne million unique images was not possible.\nRepeating epochs does not add unique images.', 366, 319, 322, 76, size=12.5)

# A presentation-sized scientific plot: labels remain readable at slide width.
fontManager.addfont('/System/Library/Fonts/Supplemental/Georgia.ttf')
plt.rcParams.update({'font.family': 'Georgia', 'font.size': 18, 'axes.titleweight': 'normal', 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1,3,figsize=(13.12,4.64))
colors = {'cnn':'#007f83','vit':'#7854ad'}
for ax, key, title, baseline in zip(axes, ['balanced_accuracy','macro_f1','roc_auc'],
        ['Balanced accuracy','Macro F1','ROC AUC'], [.5,.4572687225,.5]):
    for model in ['cnn','vit']:
        selected = [r for r in rows if r['model']==model]
        ax.plot([int(r['training_images']) for r in selected], [float(r[key]) for r in selected],
                marker='o', markersize=7, linewidth=2.8, color=colors[model], label='CNN' if model=='cnn' else 'ViT')
    ax.axhline(baseline,color='#94a0a7',linestyle='--',linewidth=1.6)
    ax.set_xscale('log'); ax.set_xlim(65,155000); ax.set_ylim(.35,.75)
    ax.xaxis.set_major_locator(FixedLocator([100,1000,10000,100000])); ax.xaxis.set_major_formatter(FixedFormatter(['100','1k','10k','100k']))
    ax.minorticks_off(); ax.set_yticks([.4,.5,.6,.7]); ax.grid(axis='y',alpha=.16)
    ax.set_title(title,fontsize=20,pad=13); ax.tick_params(labelsize=18)
    if key=='balanced_accuracy': ax.yaxis.set_major_formatter(PercentFormatter(1,0))
axes[0].legend(loc='lower left',bbox_to_anchor=(-.02,1.13),ncol=2,frameon=False,fontsize=17,handlelength=1.5)
fig.subplots_adjust(left=.065,right=.992,bottom=.15,top=.76,wspace=.34)
fig.savefig(HERE/'scaling-chart.png',dpi=200,facecolor='white')
fig.savefig(HERE/'scaling-chart.svg',facecolor='white')
plt.close(fig)

# Slide 12: replace a duplicated table's evidence region with the chart, keeping
# the original title, subtitle, interpretation, next-step and footer structures.
s=new_ids[1]
els,box,delete=prepare_slide(s,sources[1])
for suffix in ['table','body','formulas_right']: delete(suffix)
box('title','Buzz: Does more data improve results?',32,18,656,42,size=28)
box('subtitle','October 14, 2026  |  The same 1,232 test images at every training size',32,61,656,26,size=13)
requests.append({'createImage': {'objectId':s+'_scaling_chart','url':str(HERE/'scaling-chart.png'),
    'elementProperties': {'pageObjectId':s,'size':{'width':{'magnitude':656,'unit':'PT'},'height':{'magnitude':232,'unit':'PT'}},
    'transform':{'scaleX':1,'scaleY':1,'translateX':32,'translateY':85,'unit':'PT'}}}})
box('baseline','Horizontal axis: unique training images (log scale). Gray dashed line: always-cat baseline.',32,309,656,24,size=12)
box('next','Observed: ViT improves after 1,000 images; CNN’s AUC levels off near 0.68.\nMore data did not improve every metric. Each point represents one training run.',32,337,656,40,size=13,color=TEAL,kicker='Observed:')
box('footer','Same 10 epochs at each size means more updates for larger sets; the non-cat pool also expanded.',32,380,656,20,size=9.5)

# Slide 13: all eight runs in a native table; no formulas are lost because the
# previous week's formula slide is restored and the notes retain definitions.
s=new_ids[2]
els,box,delete=prepare_slide(s,sources[2])
for suffix in ['body','formulas_right']:delete(suffix)
box('title','Buzz: All four sizes, same test set',32,18,656,42,size=28)
box('subtitle','October 14, 2026  |  Higher is better for every metric; no model wins on every measure',32,61,656,26,size=12.5)
table_id=s+'_table'
requests.extend([
    {'insertTableColumns': {'tableObjectId':table_id,'cellLocation':{'columnIndex':0},'insertRight':False,'number':1}},
    {'insertTableRows': {'tableObjectId':table_id,'cellLocation':{'rowIndex':3},'insertBelow':True,'number':5}},
    {'updatePageElementTransform': {'objectId':table_id,'applyMode':'ABSOLUTE','transform':{'scaleX':1,'scaleY':1,'translateX':36*12700,'translateY':92*12700,'unit':'EMU'}}},
])
header=['Train images','Model','Accuracy','Balanced acc.','Cat F1','Macro F1','ROC AUC']
data=[header]
for r in rows:
    data.append([f"{int(r['training_images']):,}",'CNN' if r['model']=='cnn' else 'ViT',
        f"{float(r['accuracy']):.2%}",f"{float(r['balanced_accuracy']):.2%}",
        f"{float(r['cat_f1']):.4f}",f"{float(r['macro_f1']):.4f}",f"{float(r['roc_auc']):.4f}"])
for r,vals in enumerate(data):
    for c,value in enumerate(vals):
        color={'red':1,'green':1,'blue':1} if r==0 else TEAL if vals[1]=='CNN' else PURPLE
        plain_text(table_id,value,cell=(r,c),size=12.5,bold=(r==0 or c in [0,1]),color=color,align='CENTER')
        fill=NAVY if r==0 else {'red':.92,'green':.97,'blue':.96} if vals[1]=='CNN' else {'red':.96,'green':.94,'blue':.98}
        requests.append({'updateTableCellProperties':{'objectId':table_id,
            'tableRange':{'location':{'rowIndex':r,'columnIndex':c},'rowSpan':1,'columnSpan':1},
            'tableCellProperties':{'tableCellBackgroundFill':{'solidFill':{'color':{'rgbColor':fill},'alpha':1}},'contentAlignment':'MIDDLE'},
            'fields':'tableCellBackgroundFill,contentAlignment'}})
requests.append({'updateTableRowProperties':{'objectId':table_id,'rowIndices':list(range(9)),
    'tableRowProperties':{'minRowHeight':{'magnitude':24,'unit':'PT'}},'fields':'minRowHeight'}})
for c,width in enumerate([94,54,93,112,94,94,107]):
    requests.append({'updateTableColumnProperties':{'objectId':table_id,'columnIndices':[c],
        'tableColumnProperties':{'columnWidth':{'magnitude':width,'unit':'PT'}},'fields':'columnWidth'}})
box('baseline','Always cat: 84.25% accuracy, 50% balanced accuracy, 0.4573 macro F1, 0.50 AUC.',32,313,656,25,size=12)
box('next','Next: repeat with 3 random seeds; tune on validation, then use a fresh final holdout.\nOne seed and unequal model sizes limit general conclusions about CNNs versus ViTs.',32,341,656,41,size=12.5,color=TEAL,kicker='Next:')
box('footer','100k training + validation: ≈23 minutes per model  |  Slides created with the help of AI.',32,382,656,19,size=9.5)

# Inserted table cells start empty; Slides rejects deleteText on an empty cell.
def is_empty_new_cell_delete(request):
    d = request.get('deleteText', {})
    loc = d.get('cellLocation')
    if not loc: return False
    if d.get('objectId') == new_ids[0] + '_table':
        return loc['rowIndex'] == 4
    if d.get('objectId') == new_ids[2] + '_table':
        return loc['columnIndex'] == 0 or loc['rowIndex'] >= 4
    return False
requests = [r for r in requests if not is_empty_new_cell_delete(r)]
dump('content-requests.json',requests)
dump('expected-text.json',expected)
dump('plan.json',{'week':'2026-10-14','restore_slides':['max_20261007_2','max_20261007_3'],
    'source_revision':current['revisionId'],'new_slides':[
    {'id':new_ids[0],'role':'New-week experiment design and exact image/update counts','exemplar':sources[0],'method':'duplicate native exemplar','media':'Keep/relabel 4 flow cards and native table; delete obsolete arrows and fifth card'},
    {'id':new_ids[1],'role':'Performance versus dataset size','exemplar':sources[1],'method':'duplicate native exemplar','media':'Replace table region with full uncropped 656:232 scientific chart; delete redundant formula boxes'},
    {'id':new_ids[2],'role':'All-size metrics, interpretation and next steps','exemplar':sources[2],'method':'duplicate native exemplar','media':'Expand native results table; delete redundant formula boxes'}],
    'image':str(HERE/'scaling-chart.png'),'preserve':'All original slide IDs and order; restore prior-week content and notes; Georgia/color system retained'})
print(json.dumps({'duplicate_requests':len(duplicates),'content_requests':len(requests),'expected_text_targets':len(expected)}))
