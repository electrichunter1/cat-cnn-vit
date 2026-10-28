"""Explain frozen CNN/ViT checkpoints with Grad-CAM, rollout and patch occlusion.

Run from the checkout: python -m evaluation.interpret --out reports/interpretability_20261028
This never fits a model or edits a checkpoint. All analysis uses CPU eval mode.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from data.cat_data import build_transform, NORMALIZE_MEAN, NORMALIZE_STD
from training.train import load_checkpoint, make_model

ROOT = Path(__file__).resolve().parents[1]
RUNS = {name: ROOT / f'runs/{name}_all_100808_images_seed42_20261014' for name in ('cnn', 'vit')}

def remap_image(path: str, root=ROOT) -> Path:
    """Historical evidence has Mac paths; resolve its immutable split/class/ID here."""
    path = path.replace('\\', '/')
    tail = path.split('/downloaded_images/', 1)[1]
    return Path(root) / 'data/assets/downloaded_images' / tail

def read_predictions(model):
    with (RUNS[model]/'test/predictions.csv').open(newline='') as f:
        return {Path(r['path']).stem: r for r in csv.DictReader(f)}

def category(row):
    return {(1, 1): 'TP', (0, 0): 'TN', (0, 1): 'FP', (1, 0): 'FN'}[(int(row['target']), int(row['prediction']))]

def select_examples(predictions, count=16):
    selected=[]
    for name in ('cnn','vit'):
        for kind in ('TP','TN','FP','FN'):
            candidates=[key for key in sorted(predictions[name]) if category(predictions[name][key])==kind]
            selected.extend(key for key in candidates[:2] if key not in selected)
    for key in sorted(predictions['cnn']):
        if len(selected)>=count: break
        if key not in selected: selected.append(key)
    return selected

def load_input(path):
    with Image.open(path) as image:
        original=image.convert('RGB').copy()
    tensor=build_transform(128, training=False)(original).unsqueeze(0)
    return original,tensor

def input_rgb(x):
    return np.clip((x[0].permute(1,2,0).numpy()*np.array(NORMALIZE_STD)+np.array(NORMALIZE_MEAN)),0,1)

def predict(model,x):
    with torch.no_grad():
        logits=model(x)
    return logits,logits.softmax(1)[:,1]

def gradcam(model,x):
    captured={}
    def keep(_, inputs, output):
        captured['activation']=output
        output.retain_grad()
    h=model.features.register_forward_hook(keep)
    try:
        model.zero_grad(set_to_none=True)
        logits=model(x.detach().clone().requires_grad_(True))
        (logits[:,1]-logits[:,0]).sum().backward()
        a=captured['activation']; g=a.grad
        cam=(a*g.mean((2,3),keepdim=True)).sum(1).relu().detach()[0]
        return cam.cpu().numpy(),logits.detach()
    finally:
        h.remove()
        model.zero_grad(set_to_none=True)

def vit_rollout(model,x,gelu_approximation=None):
    """Equivalent pre-norm forward, requesting all heads' attention.

    Rollout averages heads, adds residual identity, row-normalizes each layer,
    then multiplies A_last @ ... @ A_first and reads CLS -> 64 input patches.
    This descriptive routing map is not class specific and omits MLP attribution.
    """
    with torch.no_grad():
        patches=model.patch_embedding(x).flatten(2).transpose(1,2)
        tokens=torch.cat((model.class_token.expand(x.shape[0],-1,-1),patches),1)
        tokens=model.embedding_dropout(tokens+model.position_embedding)
        rollout=torch.eye(tokens.shape[1],device=x.device).expand(x.shape[0],-1,-1).clone()
        weights=[]
        for layer in model.encoder:
            n=layer.norm1(tokens)
            output,a=layer.self_attn(n,n,n,need_weights=True,average_attn_weights=False)
            tokens=tokens+layer.dropout1(output)
            n=layer.norm2(tokens)
            hidden=layer.linear1(n)
            # The deployed fused CUDA Transformer can use tanh GELU. An
            # explicit override lets its instrumented replay match that kernel;
            # callers must still check logits against the untouched model.
            activated=(F.gelu(hidden,approximate=gelu_approximation)
                       if gelu_approximation is not None else layer.activation(hidden))
            tokens=tokens+layer.dropout2(layer.linear2(layer.dropout(activated)))
            weights.append(a.cpu().numpy())
            averaged=a.mean(1)+torch.eye(a.shape[-1],device=x.device)[None]
            averaged=averaged/averaged.sum(-1,keepdim=True)
            rollout=averaged@rollout
        logits=model.head(model.norm(tokens[:,0]))
        heat=rollout[:,0,1:]
        heat=heat/heat.sum(1,keepdim=True)
        return heat.reshape(-1,8,8).cpu().numpy()[0],logits,weights

def occlusion(model,x,chunk=16):
    base_logits,base_score=predict(model,x)
    variants=x.repeat(64,1,1,1)
    for idx in range(64):
        row,col=divmod(idx,8)
        # Zero in normalized space equals fixed mean RGB, not black.
        variants[idx,:,row*16:(row+1)*16,col*16:(col+1)*16]=0
    logits=torch.cat([predict(model,variants[i:i+chunk])[0] for i in range(0,64,chunk)])
    drop_score=(base_score-logits.softmax(1)[:,1]).cpu().numpy().reshape(8,8)
    base_margin=(base_logits[:,1]-base_logits[:,0])
    drop_margin=(base_margin-(logits[:,1]-logits[:,0])).cpu().numpy().reshape(8,8)
    return drop_score,drop_margin,base_logits

def coarsen(cam):
    return F.adaptive_avg_pool2d(torch.tensor(cam)[None,None],(8,8))[0,0].numpy()

def normalize(a):
    low,high=float(a.min()),float(a.max())
    return (a-low)/(high-low) if high>low else np.zeros_like(a)

def correlation(a,b):
    a=np.asarray(a).flatten();b=np.asarray(b).flatten()
    if a.std()<1e-12 or b.std()<1e-12: return None
    return float(np.corrcoef(a,b)[0,1])

def masked_score(model,x,indices):
    variants=x.repeat(len(indices),1,1,1)
    for i,patches in enumerate(indices):
        for patch in patches:
            row,col=divmod(int(patch),8)
            variants[i,:,row*16:(row+1)*16,col*16:(col+1)*16]=0
    return predict(model,variants)[1].numpy()

def summarize(values):
    a=np.asarray(values,float)
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'se':float(a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0.0}

def make_figure(original,x,maps,meta,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    fig,axes=plt.subplots(1,6,figsize=(17,3.4),layout='constrained')
    rgb=input_rgb(x)
    axes[0].imshow(original);axes[0].set_title(f'Full photo\n{original.width} × {original.height}')
    axes[1].imshow(rgb);axes[1].set_title('Actual model input\n128 × 128; whole image')
    for coord in range(16,128,16):
        axes[1].axhline(coord-.5,color='white',alpha=.22,lw=.5);axes[1].axvline(coord-.5,color='white',alpha=.22,lw=.5)
    axes[1].add_patch(plt.Rectangle((55.5,55.5),16,16,fill=False,edgecolor='cyan',lw=1))
    cam=F.interpolate(torch.tensor(normalize(maps['cnn_gradcam']))[None,None],size=(128,128),mode='bilinear',align_corners=False)[0,0].numpy()
    axes[2].imshow(rgb);axes[2].imshow(cam,cmap='inferno',alpha=.55,vmin=0,vmax=1)
    axes[2].set_title('CNN Grad-CAM\ncat − non-cat margin')
    axes[3].imshow(rgb);axes[3].imshow(normalize(maps['vit_rollout']),extent=(-.5,127.5,127.5,-.5),cmap='inferno',alpha=.55,vmin=0,vmax=1,interpolation='nearest')
    axes[3].set_title('ViT attention rollout\nclass agnostic routing')
    limit=max(float(np.abs(maps[n+'_occlusion']).max()) for n in ('cnn','vit')) or .01
    for ax,name in zip(axes[4:],('cnn','vit')):
        ax.imshow(rgb)
        im=ax.imshow(maps[name+'_occlusion'],extent=(-.5,127.5,127.5,-.5),cmap='RdBu_r',alpha=.7,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),interpolation='nearest')
        ax.set_title(f'{name.upper()} patch occlusion\nred: masking lowers P(cat)')
    fig.colorbar(im,ax=axes[4:],shrink=.72,label='Δ P(cat); same scale in this row',pad=.02)
    for ax in axes: ax.axis('off')
    fig.suptitle(f"{meta['image_id']} · truth: {meta['label']} · CNN P(cat)={meta['cnn_cat_probability']:.3f} ({meta['cnn_category']}) · ViT={meta['vit_cat_probability']:.3f} ({meta['vit_category']})",fontsize=11)
    fig.savefig(path,dpi=150);plt.close(fig)

def write_gallery(out, evidence):
    """Standalone local HTML; images and numeric arrays stay beside it."""
    from html import escape
    cards=[]
    for row in evidence:
        label=escape(row['label']);image_id=row['image_id']
        caption=(f"{image_id} · {label} · CNN {row['cnn_category']} "
                 f"P(cat)={row['cnn_cat_probability']:.3f} · ViT {row['vit_category']} "
                 f"P(cat)={row['vit_cat_probability']:.3f}")
        cards.append(f'<figure data-label="{label}"><a href="{row["figure"]}"><img loading="lazy" src="{row["figure"]}" alt="{escape(caption)}"></a><figcaption>{escape(caption)}</figcaption></figure>')
    html='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CNN and ViT: what changes the decision?</title><style>body{font:16px/1.6 system-ui;margin:36px auto;max-width:1600px;padding:0 24px;background:#faf9f6;color:#222}h1{font-size:34px;line-height:1.2}p{max-width:980px}figure{margin:24px 0;padding:16px;background:white;border:1px solid #ddd}img{width:100%;height:auto}figcaption{font-size:13px}a{color:#234d73}button{font:inherit;background:white;border:1px solid #aaa;padding:6px 16px;margin-right:8px;cursor:pointer}button[aria-pressed=true]{background:#234d73;color:white}code{font-size:14px}</style><h1>CNN and ViT: what changes the decision?</h1><p>Frozen checkpoints trained on 100,808 images. These 16 examples deliberately include correct and incorrect predictions; they do not estimate dataset-wide performance. Click an image to enlarge it.</p><p>From left: full photo, actual 128×128 input, CNN Grad-CAM for the cat minus non-cat score, class-agnostic ViT attention rollout, and signed patch occlusion for both models. Red occlusion means replacing that 16×16 patch by fixed mean RGB lowers P(cat); blue means it raises P(cat). The cyan square marks the middle 16×16 pixels, not a crop used by either model.</p><p>Grad-CAM and rollout are scaled separately for visibility. Occlusion shares one symmetric color scale within each row. Rollout shows attention routing; it is not a class-specific explanation. Masking changes the image distribution, so even apparently faithful maps do not prove an object-level causal explanation.</p><p><a href="INTERPRETATION.md">Written interpretation</a> · <a href="interpretation_metrics.json">Raw evidence and limitations</a> · <a href="heatmap_examples.csv">Selected examples</a> · <a href="heatmap_deletion.csv">Deletion diagnostics</a></p><div id="filters"><button aria-pressed="true" data-filter="all">All 16</button><button aria-pressed="false" data-filter="cat">Cats</button><button aria-pressed="false" data-filter="non-cat">Non-cats</button></div>'+''.join(cards)+"<script>document.querySelectorAll('button[data-filter]').forEach(b=>b.onclick=()=>{document.querySelectorAll('button[data-filter]').forEach(x=>x.setAttribute('aria-pressed',x===b));document.querySelectorAll('figure').forEach(f=>f.hidden=b.dataset.filter!=='all'&&f.dataset.label!==b.dataset.filter)})</script></html>"
    (out/'gallery.html').write_text(html)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'reports/interpretability_20261028')
    parser.add_argument('--examples',type=int,default=16)
    parser.add_argument('--sanity-sample',type=int,default=32)
    args=parser.parse_args();start=time.time(); torch.set_num_threads(4)
    out=args.out.resolve();heatdir=out/'heatmaps';heatdir.mkdir(parents=True,exist_ok=True)
    predictions={n:read_predictions(n) for n in RUNS}
    models={n:load_checkpoint(RUNS[n]/'best.pt','cpu')[0] for n in RUNS}
    random_models={}
    for n in RUNS:
        torch.manual_seed(20261028);random_models[n]=make_model(n).eval()
    examples=select_examples(predictions,args.examples)
    evidence=[];max_errors=[];random_comparisons=[]
    all_ids=sorted(predictions['cnn'])
    # Fixed balanced class sample; this is explanatory diagnosis of a previously used test set.
    sanity=[]
    rng=np.random.default_rng(20261028)
    for target in ('0','1'):
        ids=[k for k in all_ids if predictions['cnn'][k]['target']==target]
        sanity.extend(sorted(rng.choice(ids,args.sanity_sample//2,replace=False).tolist()))
    todo=list(dict.fromkeys(examples+sanity))
    sanity_rows=[]
    for number,image_id in enumerate(todo):
        row=predictions['cnn'][image_id];original,x=load_input(remap_image(row['path']))
        maps={};details={'image_id':image_id,'label':'cat' if int(row['target']) else 'non-cat',
                       'path_relative':str(remap_image(row['path']).relative_to(ROOT))}
        cam,cam_logits=gradcam(models['cnn'],x)
        rollout,roll_logits,attention=vit_rollout(models['vit'],x)
        baseline_vit=predict(models['vit'],x)[0]
        roll_error=float((roll_logits-baseline_vit).abs().max());max_errors.append(roll_error)
        if roll_error>2e-5: raise RuntimeError(f'Instrumented ViT logits differ by {roll_error}')
        maps['cnn_gradcam']=cam;maps['vit_rollout']=rollout
        score_cache={}
        for n in RUNS:
            score_drop,margin_drop,base=occlusion(models[n],x)
            maps[n+'_occlusion']=score_drop;maps[n+'_occlusion_margin']=margin_drop
            score=float(base.softmax(1)[0,1]);score_cache[n]=score
            details[n+'_cat_probability']=score
            details[n+'_category']=category(predictions[n][image_id])
            details[n+'_prediction_live']='cat' if int(base.argmax(1)[0]) else 'non-cat'
            details[n+'_historical_score_abs_error']=abs(score-float(predictions[n][image_id]['cat_score']))
        details['rollout_logit_max_abs_error']=roll_error
        details['cnn_gradcam_all_zero']=bool(np.max(cam)<=0)
        if image_id in examples:
            filename=f'{examples.index(image_id)+1:02d}_{image_id}'
            np.savez_compressed(heatdir/f'{filename}.npz',**maps,vit_attention=np.array(attention))
            make_figure(original,x,maps,details,heatdir/f'{filename}.png')
            details['figure']=f'heatmaps/{filename}.png';evidence.append(details)
        if image_id in sanity:
            randomcam,_=gradcam(random_models['cnn'],x)
            randomroll,_,_=vit_rollout(random_models['vit'],x)
            for n,attribution in [('cnn',coarsen(cam)),('vit',rollout)]:
                # Deletion of 16/64 patches = 25% image area. Positive supports cat.
                rng_image=np.random.default_rng(int(image_id,16) % (2**32))
                random_indices=[rng_image.choice(64,16,replace=False).tolist() for _ in range(5)]
                methods={'occlusion':maps[n+'_occlusion'],'gradcam' if n=='cnn' else 'rollout':attribution}
                indices=[np.argsort(values.flatten(),kind='stable')[-16:].tolist() for values in methods.values()]+random_indices
                scores=masked_score(models[n],x,indices)
                random_drop=float(score_cache[n]-scores[len(methods):].mean())
                for i,method in enumerate(methods):
                    sanity_rows.append({'image_id':image_id,'target':int(row['target']),'model':n,'method':method,
                                        'base_cat_probability':score_cache[n],'top25_drop':float(score_cache[n]-scores[i]),
                                        'random25_drop':random_drop,'top_minus_random_drop':float(scores[len(methods):].mean()-scores[i]),
                                        'zero_attribution':bool(np.max(np.abs(methods[method]))<1e-12)})
            random_comparisons.append({'image_id':image_id,
                                      'cnn_cam_pearson_trained_vs_random':correlation(coarsen(cam),coarsen(randomcam)),
                                      'vit_rollout_pearson_trained_vs_random':correlation(rollout,randomroll)})
        print(f'{number+1}/{len(todo)} {image_id}',flush=True)
    with (out/'heatmap_examples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=evidence[0].keys());w.writeheader();w.writerows(evidence)
    with (out/'heatmap_deletion.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sanity_rows[0].keys());w.writeheader();w.writerows(sanity_rows)
    aggregate={}
    for n in RUNS:
        for method in sorted({r['method'] for r in sanity_rows if r['model']==n}):
            rows=[r for r in sanity_rows if r['model']==n and r['method']==method]
            aggregate[f'{n}_{method}']={key:summarize([r[key] for r in rows]) for key in ('top25_drop','random25_drop','top_minus_random_drop')}
            aggregate[f'{n}_{method}']['zero_maps']=sum(r['zero_attribution'] for r in rows)
    result={'scope':'Frozen 100,808-image-trained checkpoints; no fitting/tuning. Explanatory test-set diagnosis.',
            'target':'cat minus non-cat logit margin for Grad-CAM; P(cat) drops for signed occlusion; rollout is class agnostic',
            'pixel_baseline':'zero normalized input = RGB ImageNet mean (0.485,0.456,0.406)',
            'selection':'First two image IDs lexicographically in each CNN/ViT TP/TN/FP/FN category, de-duplicated, then first remaining IDs to 16.',
            'examples':evidence,'sanity_sample_size':len(sanity),'sanity_class_counts':{'cat':len(sanity)//2,'non_cat':len(sanity)//2},
            'sanity_seed':20261028,'deletion_patch_count':16,'random_repetitions_per_image':5,
            'rollout_logit_tolerance':2e-5,'rollout_max_logit_abs_error':max(max_errors),
            'checkpoint_sha256':{n:hashlib.sha256((RUNS[n]/'best.pt').read_bytes()).hexdigest() for n in RUNS},
            'deletion':aggregate,'random_weight_map_comparisons':random_comparisons,
            'elapsed_seconds':time.time()-start,
            'limits':['Small selected explanatory sample, not a new generalization score.','Masked images are out of distribution; singleton and multi-patch effects need not add.','Grad-CAM clips negative evidence and can be all zero.','Rollout averages heads and ignores MLP/feature signs; it is not proof of class evidence.','Per-image heatmaps are scaled for visibility, not calibrated or comparable absolute importance.','No segmentation/bounding-box overlap measured; object claims require human review.']}
    (out/'interpretation_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    write_gallery(out,evidence)
    print(json.dumps({'out':str(out),'seconds':time.time()-start,'rollout_max_error':max(max_errors)},indent=2))

if __name__=='__main__':main()
