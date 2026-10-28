"""Render compact scientific figures for the October 28 seminar slides."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[1]
colors=['#007a80','#77509a']
fig,axs=plt.subplots(1,2,figsize=(12,3.7),layout='constrained')
for ax in axs:
 ax.spines[['top','right']].set_visible(False)
 ax.set_ylim(0,1)
 ax.set_yticks(np.arange(0,1.01,.25),labels=['0%','25%','50%','75%','100%'])
values=[(841/1038+85/194)/2,(835/1038+64/194)/2]
axs[0].bar(['CNN','ViT'],values,color=colors,width=.55)
axs[0].axhline(.5,ls='--',color='#777777')
axs[0].set_title('Balanced accuracy gives both classes equal weight')
for i,v in enumerate(values):axs[0].text(i,v+.025,f'{v:.2%}',ha='center',fontsize=14,fontweight='bold')
x=np.arange(2)
for i,(n,vals) in enumerate([('CNN',[841/1038,85/194]),('ViT',[835/1038,64/194])]):
 axs[1].bar(x+(i-.5)*.32,vals,.32,label=n,color=colors[i])
 for j,v in enumerate(vals):axs[1].text(j+(i-.5)*.32,v+.02,f'{v:.1%}',ha='center',fontsize=11)
axs[1].set_xticks(x,labels=['Cats found','Non-cats rejected'])
axs[1].legend(frameon=False)
axs[1].set_title('Most non-cats are still mistaken for cats')
fig.savefig(out/'slide_metrics.png',dpi=180)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,3.7),layout='constrained')
for i,n in enumerate(['cnn','vit']):
 rows=[json.loads(s) for s in (root/f'runs/{n}_all_100808_images_seed42_20261014/history.jsonl').read_text().splitlines()]
 ax=axs[i]
 for k,style,c in [('train','-',colors[i]),('validation','--','#344b56')]:
  ax.plot([r['epoch']for r in rows],[r[k]['balanced_accuracy']for r in rows],style,marker='o',label='Training' if k=='train' else 'Validation',color=c)
 ax.set_ylim(.45,.8)
 ax.set_title(n.upper())
 ax.set_xlabel('Epoch')
 ax.set_ylabel('Balanced accuracy')
 ax.legend(frameon=False)
 ax.spines[['top','right']].set_visible(False)
 ax.axvline(2 if n=='cnn' else 5,color='#999',ls=':')
 ax.set_yticks([.5,.6,.7,.8],labels=['50%','60%','70%','80%'])
fig.savefig(out/'slide_curves.png',dpi=180)
plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
Y,X=np.indices((128,128))
image=np.stack([X/127,Y/127,(X+Y)/254],2)
for ax in axs:
 ax.set_xticks([])
 ax.set_yticks([])
axs[0].imshow(image)
axs[0].set_title('Whole 128 × 128 input')
axs[1].imshow(image)
axs[1].set_xticks(np.arange(-.5,128,16),minor=True)
axs[1].set_yticks(np.arange(-.5,128,16),minor=True)
axs[1].grid(which='minor',color='white',lw=.8)
axs[1].tick_params(which='minor',length=0)
axs[1].set_title('ViT: all 64 image patches + CLS')
axs[2].imshow(np.ones((8,8)),vmin=0,vmax=1,cmap='Greens')
axs[2].set_title('Both trained models respond: 64 / 64')
for y in range(8):
 for x in range(8):axs[2].text(x,y,'✓',ha='center',va='center',color='white',fontsize=12)
fig.savefig(out/'slide_coverage.png',dpi=180)
plt.close(fig)
