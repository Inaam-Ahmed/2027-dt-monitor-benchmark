import json, glob, os
cfg=json.load(open('final_cfg.json')); H=cfg['H']; LR=cfg['LR']; W=cfg['W']
g=lambda d,m,s,w: f'{d}/res_{m}_s{s}_W{w}_h{H}_lr{LR:g}.npz'
def arxsel(d):
    ms=[json.load(open(f)) for f in glob.glob(f'{d}/meta_arx_*.json')]; b=min(ms,key=lambda m:m['val_mse']); return b['tag'].split('_W')[1]
L21=arxsel('arxout'); L22=arxsel('h22arx')
S=range(5)
ex=lambda d,m,w,SS: [s for s in SS if os.path.exists(g(d,m,s,w))]
reg21={'twin':[{'kind':'res','file':g('final','twin',s,W)} for s in ex('final','twin',W,S)],
 'arx':[{'kind':'res','file':f'arxout/res_arx_s0_W{L21}.npz'}],
 'ar':[{'kind':'res','file':g('final','ar',s,W)} for s in ex('final','ar',W,S)],
 'fc':[{'kind':'fc','file':g('final','fc',s,W)} for s in ex('final','fc',W,S)],
 'dual':[{'kind':'dual','twin':g('final','twin',s,W),'fc':g('final','fc',s,W)} for s in ex('final','fc',W,S)],
 'pca':[{'kind':'base','file':f'baseout/base_s{s}.npz','name':'pca'} for s in S],
 'ae':[{'kind':'base','file':f'baseout/base_s{s}.npz','name':'ae'} for s in S],
 'iforest':[{'kind':'base','file':f'baseout/base_s{s}.npz','name':'iforest'} for s in S]}
json.dump(reg21,open('reg21.json','w'),indent=1)
regW={f'twin_W{w}':[{'kind':'res','file':g('final','twin',s,w)} for s in ex('final','twin',w,S)] for w in (10,30,60)}
regW.update({f'arx_W{l}':[{'kind':'res','file':f'arxout/res_arx_s0_W{l}.npz'}] for l in (5,10,30,60)})
json.dump(regW,open('regW.json','w'),indent=1)
S3=range(3)
reg22={'twin':[{'kind':'res','file':g('h22','twin',s,W)} for s in S3],
 'arx':[{'kind':'res','file':f'h22arx/res_arx_s0_W{L22}.npz'}],
 'fc':[{'kind':'fc','file':g('h22','fc',s,W)} for s in S3],
 'dual':[{'kind':'dual','twin':g('h22','twin',s,W),'fc':g('h22','fc',s,W)} for s in S3],
 'pca':[{'kind':'base','file':f'h22base/base_s{s}.npz','name':'pca'} for s in S],
 'ae':[{'kind':'base','file':f'h22base/base_s{s}.npz','name':'ae'} for s in S],
 'iforest':[{'kind':'base','file':f'h22base/base_s{s}.npz','name':'iforest'} for s in S]}
json.dump(reg22,open('reg22.json','w'),indent=1)
reg22W={f'arx_W{l}':[{'kind':'res','file':f'h22arx/res_arx_s0_W{l}.npz'}] for l in (5,10,30,60)}
json.dump(reg22W,open('reg22W.json','w'),indent=1)
print('ok',W,H,LR,L21,L22)
