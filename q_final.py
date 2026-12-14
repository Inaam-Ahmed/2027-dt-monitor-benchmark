import json, glob, subprocess, os, time, shutil
os.chdir(os.path.dirname(os.path.abspath(__file__)))
while not os.path.exists('hpo/done'): time.sleep(30)
metas=[json.load(open(f)) for f in glob.glob('hpo/meta_twin_*.json')]
best=min(metas,key=lambda m:m['best_val']); tag=best['tag']
H=int(tag.split('_h')[1].split('_')[0]); LR=float(tag.split('_lr')[1])
json.dump(dict(best=tag,H=H,LR=LR,all={m['tag']:m['best_val'] for m in metas}),open('final_cfg.json','w'),indent=1)
os.makedirs('final',exist_ok=True)
def run(mode,s,W,npz=None,out='final'):
    t=f'{mode}_s{s}_W{W}_h{H}_lr{LR:g}'
    if os.path.exists(f'{out}/res_{t}.npz'): return
    env=dict(os.environ); 
    if npz: env['HAI_NPZ']=npz
    with open(f'{out}/log_{t}.txt','w') as f: subprocess.run(['python','twin2.py',mode,str(s),str(W),str(H),str(LR),'15',out],stdout=f,stderr=subprocess.STDOUT,env=env)
# reuse HPO seed-0 run for W=60
for ext in ('res','meta','model'):
    for f in glob.glob(f'hpo/{ext}_{tag}.*'): shutil.copy(f,'final/')
run('twin',0,10); run('twin',0,30)
vm={W:json.load(open(f'final/meta_twin_s0_W{W}_h{H}_lr{LR:g}.json'))['best_val'] for W in (10,30,60)}
Wb=min(vm,key=vm.get); cfg=json.load(open('final_cfg.json')); cfg.update(W=Wb,valW=vm); json.dump(cfg,open('final_cfg.json','w'),indent=1)
for s in range(1,5): run('twin',s,Wb)
for s in range(5): run('fc',s,Wb)
for s in range(5): run('ar',s,Wb)
for W in (10,30,60):
    for s in range(1,5): run('twin',s,W)
open('final/done','w').write('ok')
os.makedirs('h22',exist_ok=True)
for s in range(3):
    for mode in ('twin','fc'): run(mode,s,Wb,'hai22.npz','h22')
open('h22/done','w').write('ok')
