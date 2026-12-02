"""Second linear probe family: fixed regularized multinomial cross entropy."""
import os
os.environ['OMP_NUM_THREADS']='2'
import json
from pathlib import Path
import numpy as np
import torch
from fit import weights,read
R=Path(__file__).resolve().parent
torch.set_num_threads(2)
def train(x,y,meta):
 torch.manual_seed(20261105);scale=float(np.sqrt(np.mean(x*x)));xx=torch.tensor(x/scale,dtype=torch.float32);yy=torch.tensor(y,dtype=torch.long);ww=torch.tensor(weights(meta),dtype=torch.float32);layer=torch.nn.Linear(128,256,bias=False);torch.nn.init.zeros_(layer.weight);opt=torch.optim.LBFGS(layer.parameters(),lr=1,max_iter=200,tolerance_grad=1e-6,tolerance_change=1e-8,line_search_fn='strong_wolfe');history=[]
 def closure():
  opt.zero_grad();loss=(torch.nn.functional.cross_entropy(layer(xx),yy,reduction='none')*ww).sum()+1e-4/2*layer.weight.square().sum();loss.backward();history.append(float(loss.detach()));return loss
 opt.step(closure);return layer.weight.detach().numpy().T/scale,dict(calls=len(history),initial_loss=history[0],final_loss=history[-1],weight_l2=1e-4,max_iter=200)
def main():
 C=np.load(R/'features.npz')['carrier'];cm=read('carrier_metadata');tr=np.array([m['split']=='train' for m in cm]);dv=np.array([m['split']=='dev' for m in cm]);te=np.array([m['split']=='test' for m in cm]);y=np.array([m['destination'] for m in cm]);p,training=train(C[tr],y[tr],[m for m,t in zip(cm,tr) if t]);dev=float(np.mean((C[dv]@p).argmax(1)==y[dv]));p,refit=train(C[~te],y[~te],[m for m,t in zip(cm,te) if not t]);np.save(R/'ce_coef.npy',p);info=dict(dev=dev,test_single=float(np.mean((C[te]@p).argmax(1)==y[te])),training=training,refit=refit,selection='fixed L2=1e-4; no native-test tuning; zero bias; multinomial cross entropy');(R/'ce_training.json').write_text(json.dumps(info));print(json.dumps(info))
if __name__=='__main__':main()
