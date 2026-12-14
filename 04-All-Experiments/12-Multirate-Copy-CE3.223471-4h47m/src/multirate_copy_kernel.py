"""Tiled SM86 conditional-copy loss. No quadratic score tensor leaves a tile."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(Q, K, GATE, GEN, X, Y, DEN, NUM, T: tl.constexpr, D: tl.constexpr,
             M: tl.constexpr, N: tl.constexpr):
    tile, batch = tl.program_id(0), tl.program_id(1)
    i = tile*M + tl.arange(0,M)
    f = tl.arange(0,D)
    base = batch*T
    q = tl.load(Q + (base+i[:,None])*D+f[None,:], mask=i[:,None]<T, other=0.)
    gate = tl.load(GATE+base+i, mask=i<T, other=0.)
    y = tl.load(Y+base+i, mask=i<T, other=-1)
    md = tl.full((M,), 0., tl.float32)
    mn = tl.load(GEN+base+i, mask=i<T, other=0.)
    ld = tl.full((M,), 1., tl.float32)
    ln = tl.full((M,), 1., tl.float32)
    for off in range(0,tl.cdiv((tile+1)*M,N)):
        j = off*N+tl.arange(0,N)
        k = tl.load(K+(base+j[:,None])*D+f[None,:], mask=j[:,None]<T, other=0.)
        x = tl.load(X+base+j,mask=j<T,other=-2)
        u = tl.dot(q,tl.trans(k))*(D**-.5) + gate[:,None]
        u = tl.where((i[:,None]>=j[None,:]) & (j[None,:]<T), u, -float("inf"))
        match = tl.where(x[None,:]==y[:,None],u,-float("inf"))
        nd = tl.maximum(md,tl.max(u,1))
        nn = tl.maximum(mn,tl.max(match,1))
        ld = ld*tl.exp(md-nd) + tl.sum(tl.exp(u-nd[:,None]),1)
        ln = ln*tl.exp(mn-nn) + tl.sum(tl.exp(match-nn[:,None]),1)
        md, mn = nd, nn
    tl.store(DEN+base+i, md+tl.log(ld), mask=i<T)
    tl.store(NUM+base+i, mn+tl.log(ln), mask=i<T)


@triton.jit
def _backward(Q, K, GATE, X, Y, DEN, NUM, UP, OUT, T:tl.constexpr, D:tl.constexpr,
              B:tl.constexpr, QUERY:tl.constexpr):
    tile, batch = tl.program_id(0), tl.program_id(1)
    row = tile*B+tl.arange(0,B)
    f = tl.arange(0,D)
    base = batch*T
    acc = tl.full((B,D),0.,tl.float32)
    if QUERY:
        q = tl.load(Q+(base+row[:,None])*D+f[None,:],mask=row[:,None]<T,other=0.)
        y = tl.load(Y+base+row,mask=row<T,other=-1)
        ga = tl.load(GATE+base+row,mask=row<T,other=0.)
        den = tl.load(DEN+base+row,mask=row<T,other=0.)
        num = tl.load(NUM+base+row,mask=row<T,other=0.)
        # Gradient can be an expanded scalar (handled by contiguous() on entry).
        up = tl.load(UP+base+row,mask=row<T,other=0.)
        for off in range(0,tile+1):
            j = off*B+tl.arange(0,B)
            k = tl.load(K+(base+j[:,None])*D+f[None,:],mask=j[:,None]<T,other=0.)
            x = tl.load(X+base+j,mask=j<T,other=-2)
            u = tl.dot(q,tl.trans(k))*(D**-.5)+ga[:,None]
            valid = (row[:,None]>=j[None,:]) & (j[None,:]<T)
            u = tl.where(valid,u,-float("inf"))
            p = tl.exp(u-den[:,None])-tl.exp(tl.where(y[:,None]==x[None,:],u-num[:,None],-float("inf")))
            ds = (p * up[:,None] * (D**-.5)).to(k.dtype)
            acc += tl.dot(ds,k)
    else:
        k = tl.load(K+(base+row[:,None])*D+f[None,:],mask=row[:,None]<T,other=0.)
        x = tl.load(X+base+row,mask=row<T,other=-2)
        for off in range(tile,tl.cdiv(T,B)):
            i = off*B+tl.arange(0,B)
            q = tl.load(Q+(base+i[:,None])*D+f[None,:],mask=i[:,None]<T,other=0.)
            y = tl.load(Y+base+i,mask=i<T,other=-1)
            ga = tl.load(GATE+base+i,mask=i<T,other=0.)
            den = tl.load(DEN+base+i,mask=i<T,other=0.)
            num = tl.load(NUM+base+i,mask=i<T,other=0.)
            up = tl.load(UP+base+i,mask=i<T,other=0.)
            u = tl.dot(k,tl.trans(q))*(D**-.5)+ga[None,:]
            u = tl.where((i[None,:]>=row[:,None]) & (i[None,:]<T),u,-float("inf"))
            p = tl.exp(u-den[None,:])-tl.exp(tl.where(x[:,None]==y[None,:],u-num[None,:],-float("inf")))
            ds = (p * up[None,:] * (D**-.5)).to(q.dtype)
            acc += tl.dot(ds,q)
    tl.store(OUT+(base+row[:,None])*D+f[None,:],acc,mask=row[:,None]<T)


class _CopyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, gate, gen, x, y):
        q,k,gate,gen,x,y = (a.contiguous() for a in (q,k,gate,gen,x,y))
        batch,t,d = q.shape
        den,num = torch.empty_like(gen),torch.empty_like(gen)
        _forward[(triton.cdiv(t,32),batch)](q,k,gate,gen,x,y,den,num,t,d,32,64)
        ctx.save_for_backward(q,k,gate,gen,x,y,den,num)
        return den-num

    @staticmethod
    def backward(ctx, upstream):
        q,k,gate,gen,x,y,den,num = ctx.saved_tensors
        batch,t,d = q.shape
        upstream = upstream.contiguous()
        dq,dk = torch.empty_like(q),torch.empty_like(k)
        grid = (triton.cdiv(t,32),batch)
        for out,query in ((dq,True),(dk,False)):
            _backward[grid](q,k,gate,x,y,den,num,upstream,out,t,d,32,query)
        generator_mass = (gen-num).exp()
        return dq, dk, upstream*(generator_mass-(-den).exp()), -upstream*generator_mass, None, None


copy_loss = _CopyLoss.apply
