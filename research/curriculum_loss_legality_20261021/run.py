'__COT_PRIVATE_TEXT_00000__'
from pathlib import Path
import argparse
import hashlib
import sys
import torch

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'research/curriculum_trace_errors_20261021'))
import audit

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--lambda',dest='lam',type=int,choices=[1,4,16],required=True)
    p.add_argument('--per-cell',type=int,default=8)
    p.add_argument('--batch',type=int,default=64)
    args=p.parse_args()
    torch.set_num_threads(4)
    audit.OUT=ROOT/'research/curriculum_loss_legality_20261021'
    folder=ROOT/'__COT_PRIVATE_TEXT_00001__'
    for name,file in [('best','best'),('last','latest')]:
        ck=folder/'checkpoints'/(file+'.pt')
        entry={'id':f'lambda{args.lam}_{name}','run':str(folder),'kind':'context',
               'protocol':'dfs_state','scale':'curriculum','lambda':args.lam,
               'checkpoint_name':file,'checkpoint_label':name,
               'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest()}
        audit.run(entry,args.per_cell,args.batch)

if __name__=='__main__':main()
