import json, subprocess, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
cfg=json.load(open('final_cfg.json')); H=cfg['H']; LR=cfg['LR']; W=cfg['W']
while subprocess.run(['pgrep','-f','twin2.py twin 4 '],capture_output=True).returncode==0: time.sleep(20)
def run(mode,s,W,npz=None,out='final'):
    t=f'{mode}_s{s}_W{W}_h{H}_lr{LR:g}'
    if os.path.exists(f'{out}/res_{t}.npz'): return
    env=dict(os.environ)
    if npz: env['HAI_NPZ']=npz
    with open(f'{out}/log_{t}.txt','w') as f: subprocess.run(['python','twin2.py',mode,str(s),str(W),str(H),str(LR),'15',out],stdout=f,stderr=subprocess.STDOUT,env=env)
run('twin',3,W)  # no-op if finished
run('twin',4,W)
for s in range(5): run('fc',s,W)
os.makedirs('h22',exist_ok=True)
for s in range(3):
    for mode in ('twin','fc'): run(mode,s,W,'hai22.npz','h22')
open('h22/done','w').write('ok')
for s in range(3): run('ar',s,W)
open('final/done','w').write('ok')
for s in (1,2):
    for w in (10,30): run('twin',s,w)
open('final/done_win','w').write('ok')
