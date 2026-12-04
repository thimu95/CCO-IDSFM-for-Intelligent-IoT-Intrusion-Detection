import torch, numpy as np,pandas as pd,zipfile, pathlib, json
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score
p=pathlib.Path(__file__).parent; torch.set_num_threads(2)
D={}
for name,file,label in [('CIC','test.zip','label'),('TON','train_test_network.zip','type')]:
 with zipfile.ZipFile(p.parent/file) as z:
  cols=['flow_duration','Protocol Type',label] if name=='CIC' else ['duration','proto',label]
  d=pd.read_csv(z.open(next(x for x in z.namelist() if x.endswith('.csv'))),usecols=cols)
 proto=d['Protocol Type'] if name=='CIC' else d.proto.map({'tcp':6,'udp':17,'icmp':1}); x=pd.DataFrame({'duration':d.flow_duration if name=='CIC' else d.duration,'tcp':(proto==6).astype(int),'udp':(proto==17).astype(int),'icmp':(proto==1).astype(int)}); y=(d[label].str.lower()!=('benigntraffic' if name=='CIC' else 'normal')).astype(int).to_numpy(); D[name]=(x.to_numpy(dtype='float32'),y,pd.util.hash_pandas_object(x,index=False).to_numpy(),d[label].to_numpy()); print(name,len(y),flush=True)
class Model(nn.Module):
 def __init__(self):
  super().__init__(); self.a=nn.Parameter(torch.randn(4,8)*.1);self.b=nn.Parameter(torch.zeros(4,8));self.cls=nn.Parameter(torch.zeros(1,1,8));self.enc=nn.TransformerEncoderLayer(8,2,16,batch_first=True,dropout=0);self.p=nn.Linear(3,8);self.g=nn.Linear(16,8);self.c=nn.Linear(8,8);self.s=nn.Linear(8,8);self.e=nn.Linear(16,8);self.rec=nn.Linear(8,4);self.pr=nn.Linear(8,3);self.proto=nn.Parameter(torch.randn(2,8)*.1)
 def forward(self,x,q):
  f=self.enc(torch.cat([self.cls.expand(len(x),-1,-1),x[:,:,None]*self.a+self.b],1))[:,0];v=F.gelu(self.p(q));g=torch.sigmoid(self.g(torch.cat([f,v],1)));c=F.layer_norm(g*f+(1-g)*v,(8,));r=F.normalize(self.c(c));s=F.normalize(self.s(r));e=self.e(torch.cat([r,s],1));return f,c,r,s,e,-torch.cdist(e,self.proto).square()
rows=[]; hist=[]; preds=[]
for name,(x,y,g,fam) in D.items():
 for seed in [42,43,44,45,46,47,48,49,100,2024]:
  torch.manual_seed(seed);rng=np.random.default_rng(seed);a,b=next(GroupShuffleSplit(n_splits=1,train_size=.7,random_state=seed).split(x,y,g));v,t=next(GroupShuffleSplit(n_splits=1,train_size=.5,random_state=seed).split(x[b],y[b],g[b]));t=b[t];v=b[v];sc=StandardScaler().fit(x[a]);m=Model();opt=torch.optim.Adam(m.parameters(),lr=.003); ix=np.concatenate([rng.choice(a[y[a]==k],min(1000,sum(y[a]==k)),replace=False) for k in [0,1]]);X=torch.tensor(sc.transform(x[ix]));Q=torch.tensor(x[ix,1:]);Y=torch.tensor(y[ix]);
  for epoch in range(3):
   for j in torch.randperm(len(ix)).split(128):
    xx,qq,yy=X[j],Q[j],Y[j];mask=torch.rand_like(xx)<.2;ff,*_=m(xx.masked_fill(mask,0),qq);f,c,r,s,e,l=m(xx,qq); centers=torch.stack([r[yy==k].mean(0) if (yy==k).any() else r.mean(0) for k in [0,1]]);ds=torch.cdist(r,centers).square();intra=ds[torch.arange(len(j)),yy].mean();inter=F.relu(1-torch.norm(centers[0]-centers[1])).square();hard=F.relu(.2+ds[torch.arange(len(j)),yy]-ds[torch.arange(len(j)),1-yy]).mean();sim=s@s.T;pos=(yy[:,None]==yy[None,:]) & ~torch.eye(len(j),dtype=torch.bool);neg=yy[:,None]!=yy[None,:];contrast=(1-sim[pos]).mean() if pos.any() else sim.sum()*0;contrast=contrast+(F.relu(sim[neg]-.2).mean() if neg.any() else sim.sum()*0);loss=F.cross_entropy(l,yy)+.1*(intra+inter+hard+contrast+F.mse_loss(m.rec(ff),xx)+F.binary_cross_entropy_with_logits(m.pr(c),qq));opt.zero_grad();loss.backward();opt.step()
   hist.append([name,seed,epoch,float(loss.detach()),float(intra.detach()),float(inter.detach()),float(hard.detach())])
  for target in D:
   xx,yy,gg,_=D[target]; ids=t if target==name else np.arange(len(yy));ids=rng.choice(ids,min(10000,len(ids)),replace=False);m.eval();
   with torch.no_grad(): pred=m(torch.tensor(sc.transform(xx[ids])),torch.tensor(xx[ids,1:]))[-1].argmax(1).numpy()
   rows.append([name,target,seed,len(a),len(v),len(t),len(ix),len(ids),accuracy_score(yy[ids],pred),f1_score(yy[ids],pred,average='macro'),balanced_accuracy_score(yy[ids],pred)]);preds.extend(zip([name]*len(ids),[target]*len(ids),[seed]*len(ids),ids,yy[ids],pred))
  print(name,seed,flush=True)
  pd.DataFrame(rows,columns='source target seed train val test fitted evaluated accuracy macro_f1 balanced_accuracy'.split()).to_csv(p/'metrics.csv',index=False);pd.DataFrame(hist,columns='source seed epoch loss intra inter hard'.split()).to_csv(p/'history.csv',index=False)
pd.DataFrame(preds,columns='source target seed row truth prediction'.split()).to_csv(p/'predictions.csv',index=False)
