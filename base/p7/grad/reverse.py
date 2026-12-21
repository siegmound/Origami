"""Retropropagazione analitica con ricalcolo di uno strato alla volta."""
import numpy as np
from qwen import VOC,D,NAMES,NK,G,H,SCALE,norm,soft,rot
def moment(x):
    return np.einsum('ij,ij->j',x,x,dtype='d')
def unnorm(x,g,dy):
    s=np.sqrt(np.mean(x*x,-1,keepdims=True)+np.float32(1e-6))
    dh=dy*g
    return (dh-x*np.mean(dh*x,-1,keepdims=True)/(s*s))/s
def head(net,x,y,stats):
    act=norm(x,net.final)
    key='lm_head.weight'
    stats[key+'/x']=moment(act)
    n=len(x);mx=np.full(n,-np.inf,np.float32)
    top=np.empty(n,np.int32);target=np.empty(n,np.float32)
    zz=np.zeros(n,np.float64); rows=np.arange(n)
    r=np.empty((VOC,n),np.float32)
    for j in range(0,VOC,4096):
        sl=slice(j,j+4096)
        w=net.head.dense(sl)
        logits=act@w.T
        r[sl]=logits.T
        ix=np.flatnonzero((y>=j)&(y<j+len(w)))
        target[ix]=logits[ix,y[ix]-j]
        best=logits.argmax(-1)
        m=logits[rows,best]
        use=m>mx;top[use]=best[use]+j
        new=np.maximum(mx,m)
        zz*=np.exp(mx-new); mx=new
        logits-=mx[:,None]
        np.exp(logits,out=logits)
        zz+=logits.sum(axis=-1,dtype='d')
    nll=mx+np.log(zz)-target
    dx=np.zeros_like(act)
    g=np.empty(VOC,np.float64)
    for j in range(0,VOC,4096):
        sl=slice(j,j+4096)
        v=r[sl]
        v-=mx
        np.exp(v,out=v);v/=zz[None,:]
        ix=np.flatnonzero((y>=j)&(y<j+len(v)))
        v[y[ix]-j,ix]-=1
        g[sl]=moment(v.T)
        dx+=v.T@net.head.dense(sl)
    stats[key+'/g']=g
    return unnorm(x,net.final,dx),nll,top
def backward(x,dy,layer,cs,i,n,t,stats):
    q,k,v,o,gate,up,down,bq,bk,bv,n1,n2=layer
    cos,sn=[part[:t][None,None,None] for part in cs]
    store={}
    def name(a):
        return f'model.layers.{i}.'+NAMES[a]+'.weight'
    def forward(a,z):
        stats[name(a)+'/x']=moment(z)
        mat=layer[a]
        w=mat.base.dense()
        store[a]=w
        z=np.ascontiguousarray(z.T[mat.order].T)
        p=z@w.T
        p+=(z@mat.right.T)@mat.left.T
        return p
    def back(a,d):
        stats[name(a)+'/g']=moment(d)
        mat=layer[a]
        z=d@store.pop(a)
        z+=(d@mat.left)@mat.right
        return np.ascontiguousarray(z.T[np.argsort(mat.order)].T)
    z=norm(x,n1)
    Q=(forward(0,z)+bq).reshape(n,t,NK,G,H).transpose(0,2,3,1,4)
    K=(forward(1,z)+bk).reshape(n,t,NK,1,H).transpose(0,2,3,1,4)
    V=(forward(2,z)+bv).reshape(n,t,NK,1,H).transpose(0,2,3,1,4)
    Q,K=rot(Q,cos,sn),rot(K,cos,sn)
    mask=np.triu(np.full((t,t),-np.inf,dtype=np.float32),1)
    A=soft((Q@K.swapaxes(-1,-2))*SCALE+mask)
    def flat(z):return z.transpose(0,3,1,2,4).reshape(n*t,-1)
    p=x+forward(3,flat(A@V))
    z=norm(p,n2)
    a=forward(4,z)
    u=forward(5,z)
    sigmoid=1/(1+np.exp(np.clip(-a,-80,80)))
    sg=a*sigmoid
    stats[name(6)+'/x']=moment(sg*u)
    store[6]=down.base.dense()
    du=back(6,dy)
    dz=back(5,du*sg)
    da=du*u*(sigmoid+sg*(1-sigmoid)*(np.abs(a)<80))
    dz+=back(4,da)
    del u,a,sg,sigmoid,da,du
    dp=dy+unnorm(p,n2,dz)
    dVout=back(3,dp).reshape(n,t,NK,G,H).transpose(0,2,3,1,4)
    dV=(A.swapaxes(-1,-2)@dVout).sum(2,keepdims=True)
    dA=dVout@V.swapaxes(-1,-2)
    ds=(dA-np.sum(A*dA,axis=-1,keepdims=True))*A*SCALE
    dQ=rot(ds@K,cos,-sn)
    dK=rot((ds.swapaxes(-1,-2)@Q).sum(2,keepdims=True),cos,-sn)
    dz=back(0,flat(dQ))
    dz+=back(1,flat(dK))
    dz+=back(2,flat(dV))
    return dp+unnorm(x,n1,dz)
