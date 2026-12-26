"""Draw the implemented M2/M3 U-Net, not the smaller M1 proposed CNN."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[1]
fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
ax.set_xlim(-.6,6.6);ax.set_ylim(-.8,3.9);ax.axis('off')
positions=[(0,3),(1,2),(2,1),(3,0),(4,1),(5,2),(6,3)]
channels=[32,64,128,256,128,64,32]
for (x,y),width in zip(positions,channels):
    ax.add_patch(FancyBboxPatch((x-.43,y-.28),.86,.56,boxstyle='round,pad=0.02',fc='#e8f4f4',ec='#007d83',lw=1.2))
    ax.text(x,y,f'{width} channels',ha='center',va='center',fontsize=10)
for (x1,y1),(x2,y2) in zip(positions[:-1],positions[1:]):
    ax.annotate('',xy=(x2-.35,y2+.18 if y2<y1 else y2-.18),xytext=(x1+.35,y1-.18 if y2<y1 else y1+.18),arrowprops={'arrowstyle':'->','color':'#153347','lw':1.3})
for left,right in ((0,6),(1,5),(2,4)):
    x1,y1=positions[left];x2,y2=positions[right]
    ax.annotate('',xy=(x2-.47,y2),xytext=(x1+.47,y1),arrowprops={'arrowstyle':'->','linestyle':'--','color':'#75868a','lw':1})
    ax.text(3,y1+.10,'skip concatenation',ha='center',fontsize=8,color='#52656b')
ax.text(-.1,3.62,'Masked RGB input',ha='center',fontsize=11,fontweight='bold')
ax.text(5.9,3.62,'1×1 conv → RGB',ha='center',fontsize=11,fontweight='bold')
ax.text(.6,.25,'Max pool 2×2\nbetween blocks',ha='center',fontsize=10,color='#153347')
ax.text(5.5,.25,'Transpose conv 2×2\nbetween blocks',ha='center',fontsize=10,color='#153347')
ax.text(3,-.62,'Each block: [3×3 convolution → BatchNorm → ReLU] × 2',ha='center',fontsize=11)
out=ROOT/'report/figures';out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'architecture.png',dpi=180)
plt.close(fig)
