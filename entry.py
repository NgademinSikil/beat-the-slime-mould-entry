"""Beat the slime mould: grow a tube-flow network, then prune and patch it.

Food sources are the peaks plus the most crowded cells; how many, how
closely spaced, and how much coverage we aim for adapt to how much of the
population lives in dense cells, so a dense city gets a denser network
than a spread-out one. The tube-flow growth follows Tero et al.,
Science 327:439 (2010), as in the kit's blob.py. The grown network is
contracted into chains between junctions, then links are pruned and
straight shortcuts added while that improves one trade-off: track length
plus penalties for missing targets on people near track, detour between
peaks, and cut-off share. Deterministic, no internet, no stored networks.
"""
import json
import sys

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree

TARGET=[0.72,1.30,0.015]
W=[22000.,2000.,4000.]

def cover_segments(segs,people,tree):
    P=people[:,:2]; cand=set()
    for p,q in segs:
        m=max(2,int(np.hypot(*(q-p))/0.4)+1)
        samples=p+(q-p)*np.linspace(0,1,m)[:,None]
        for hits in tree.query_ball_point(samples,1.25): cand.update(hits)
    if not cand: return np.empty(0,int)
    idx=np.array(sorted(cand)); keep=np.zeros(len(idx),bool)
    for p,q in segs:
        v=q-p; t=np.clip(((P[idx]-p)@v)/max(v@v,1e-9),0,1)
        keep |= np.hypot(*(P[idx]-(p+t[:,None]*v)).T)<=1.0
    return idx[keep]

def bridges(n,chosen,edges):
    adj=[[] for _ in range(n)]
    for ei in chosen:
        a,b,_=edges[ei];adj[a].append((b,ei));adj[b].append((a,ei))
    disc=[-1]*n;low=[0]*n;out=set();timer=0
    for root in range(n):
        if disc[root]!=-1: continue
        stack=[(root,-1,iter(adj[root]))];disc[root]=low[root]=timer;timer+=1
        while stack:
            u,pe,it=stack[-1];adv=False
            for v,ei in it:
                if ei==pe: continue
                if disc[v]==-1:
                    disc[v]=low[v]=timer;timer+=1;stack.append((v,ei,iter(adj[v])));adv=True;break
                low[u]=min(low[u],disc[v])
            if not adv:
                stack.pop()
                if pe!=-1:
                    par=stack[-1][0];low[par]=min(low[par],low[u])
                    if low[u]>disc[par]: out.add(pe)
    return out

class Opt:
    def __init__(self,X,links,people,n_peaks,n_food):
        self.X=X;self.people=people;self.pop=people[:,2];self.tot=self.pop.sum();self.n_peaks=n_peaks
        adj={}
        for a,b in links:
            adj.setdefault(int(a),[]).append(int(b));adj.setdefault(int(b),[]).append(int(a))
        keep={i for i in adj if len(adj[i])!=2 or i<n_food}
        # contract chains
        self.edges=[];self.out_links=[];seen=set()
        tree=cKDTree(people[:,:2])
        for h in sorted(keep):
            for nb in adj[h]:
                if (h,nb) in seen: continue
                path=[h,nb];seen.add((h,nb));prev,cur=h,nb
                while cur not in keep:
                    nxt=[x for x in adj[cur] if x!=prev][0]
                    seen.add((cur,nxt));path.append(nxt);prev,cur=cur,nxt
                seen.add((cur,path[-2]))
                segs=[(X[path[i]],X[path[i+1]]) for i in range(len(path)-1)]
                length=sum(float(np.hypot(*(q-p))) for p,q in segs)
                self.edges.append((h,cur,length))
                self.out_links.append([(path[i],path[i+1]) for i in range(len(path)-1)])
        self.nodes=sorted(keep);self.remap={v:i for i,v in enumerate(self.nodes)}
        self.edges=[(self.remap[a],self.remap[b],l) for a,b,l in self.edges]
        self.n=len(self.nodes);self.peak_idx=[self.remap[i] for i in range(n_peaks)]
        self.cover=[]
        for ol in self.out_links:
            self.cover.append(cover_segments([(X[a],X[b]) for a,b in ol],people,tree))
        self.chosen=set(range(len(self.edges)))
        # candidate straight shortcuts between kept nodes
        T=X[self.nodes];cand=set()
        for tri in Delaunay(T).simplices:
            for a,b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):cand.add((min(a,b),max(a,b)))
        _,idx=cKDTree(T).query(T,k=min(9,self.n))
        for a in range(self.n):
            for b in idx[a][1:]:cand.add((min(a,int(b)),max(a,int(b))))
        existing={(min(a,b),max(a,b)) for a,b,_ in self.edges}
        for a,b in sorted(cand-existing):
            l=float(np.hypot(*(T[a]-T[b])))
            if l<=8:
                self.edges.append((a,b,l));self.out_links.append([(self.nodes[a],self.nodes[b])])
                self.cover.append(cover_segments([(T[a],T[b])],people,tree))
        self.pairs=[(i,j,float(np.hypot(*(X[i]-X[j])))) for i in range(n_peaks) for j in range(i+1,n_peaks)]
        self.count=np.zeros(len(people),int)
        for ei in self.chosen:self.count[self.cover[ei]]+=1
        self.length=sum(self.edges[ei][2] for ei in self.chosen)
    def pn(self,ei=None,sign=0):
        base=self.pop[self.count>0].sum()
        if ei is None:return base/self.tot
        c=self.cover[ei]
        if sign>0:return (base+self.pop[c[self.count[c]==0]].sum())/self.tot
        return (base-self.pop[c[self.count[c]==1]].sum())/self.tot
    def objective(self,chosen,pn=None):
        n,edges=self.n,self.edges
        adj=[[] for _ in range(n)]
        for ei in chosen:
            a,b,_=edges[ei];adj[a].append(b);adj[b].append(a)
        seen={self.peak_idx[0]};stack=[self.peak_idx[0]]
        while stack:
            u=stack.pop()
            for v in adj[u]:
                if v not in seen:seen.add(v);stack.append(v)
        if not all(i in seen for i in self.peak_idx):return 1e18,None
        chosen={ei for ei in chosen if edges[ei][0] in seen}
        length=sum(edges[ei][2] for ei in chosen)
        rows=[];cols=[];vals=[]
        for ei in chosen:
            a,b,l=edges[ei];rows+=[a,b];cols+=[b,a];vals+=[l,l]
        dist=dijkstra(csr_matrix((vals,(rows,cols)),shape=(n,n)),indices=self.peak_idx)
        detour=float(np.mean([dist[i,j]/s for i,j,s in self.pairs]))
        bs=bridges(n,chosen,edges)
        comp=[-1]*n;label=0;fadj=[[] for _ in range(n)]
        for ei in chosen:
            if ei not in bs:
                a,b,_=edges[ei];fadj[a].append(b);fadj[b].append(a)
        for s in range(n):
            if comp[s]!=-1:continue
            stack=[s];comp[s]=label
            while stack:
                u=stack.pop()
                for v in fadj[u]:
                    if comp[v]==-1:comp[v]=label;stack.append(v)
            label+=1
        held=np.zeros(label,int)
        for i in self.peak_idx:held[comp[i]]+=1
        tadj=[[] for _ in range(label)]
        for ei in bs:
            a,b,l=edges[ei];tadj[comp[a]].append((comp[b],l));tadj[comp[b]].append((comp[a],l))
        cut=0.;seenc=[False]*label
        for s in range(label):
            if seenc[s]:continue
            order=[s];parent={s:-1};pkm={};seenc[s]=True
            for u in order:
                for v,km in tadj[u]:
                    if not seenc[v]:seenc[v]=True;parent[v]=u;pkm[v]=km;order.append(v)
            below={u:int(held[u]) for u in order};total=sum(below.values())
            for u in reversed(order):
                if parent[u]!=-1:
                    if 0<below[u]<total:cut+=pkm[u]
                    below[parent[u]]+=below[u]
        cutoff=cut/length if length else 1
        if pn is None:
            cov=np.zeros(len(self.people),bool)
            for ei in chosen:cov[self.cover[ei]]=True
            pn=float(self.pop[cov].sum()/self.tot)
        obj=length+W[0]*max(0,TARGET[0]-pn)+W[1]*max(0,detour-TARGET[1])+W[2]*max(0,cutoff-TARGET[2])
        return obj,(length,pn,detour,cutoff)
    def prune(self,cur):
        for _ in range(400):
            cand=sorted(self.chosen,key=lambda e:-self.edges[e][2])[:70]
            best=None;bo=cur
            for ei in cand:
                o,_=self.objective(self.chosen-{ei},self.pn(ei,-1))
                if o<bo-0.01:best,bo=ei,o
            if best is None:break
            self.chosen.discard(best);self.count[self.cover[best]]-=1;self.length-=self.edges[best][2];cur=bo
        return cur
    def prune_batch(self,cur):
        for _ in range(60):
            vals=[]
            for ei in self.chosen:
                c=self.cover[ei]
                uniq=self.pop[c[self.count[c]==1]].sum()/self.tot
                vals.append((uniq*W[0]/self.edges[ei][2],ei))
            vals.sort()
            best=None;bo=cur
            for k in (50,30,18,10,5,2):
                drop={ei for _,ei in vals[:k]}
                cnt=self.count.copy()
                for ei in drop:cnt[self.cover[ei]]-=1
                pn=float(self.pop[cnt>0].sum()/self.tot)
                o,_=self.objective(self.chosen-drop,pn)
                if o<bo-0.01:best,bo=drop,o
            if best is None:break
            for ei in best:
                self.chosen.discard(ei);self.count[self.cover[ei]]-=1;self.length-=self.edges[ei][2]
            cur=bo
        return cur
    def add(self,cur):
        for _ in range(200):
            scored=[]
            for ei,(a,b,l) in enumerate(self.edges):
                if ei in self.chosen:continue
                c=self.cover[ei];gain=self.pop[c[self.count[c]==0]].sum()/self.tot
                scored.append((-(gain*W[0]+3)/l,ei))
            scored.sort();cand=[ei for _,ei in scored[:50]]
            cand+=[ei for ei in sorted((e for e in range(len(self.edges)) if e not in self.chosen),key=lambda e:self.edges[e][2])[:30] if ei not in cand]
            best=None;bo=cur
            for ei in cand:
                o,_=self.objective(self.chosen|{ei},self.pn(ei,1))
                if o<bo-0.01:best,bo=ei,o
            if best is None:break
            self.chosen.add(best);self.count[self.cover[best]]+=1;self.length+=self.edges[best][2];cur=bo
        return cur
    def run(self):
        cur,m=self.objective(self.chosen,self.pn())
        for r in range(3):
            before=cur;cur=self.prune_batch(cur);cur=self.prune(cur)
            cur=self.add(cur)
            cur=self.prune(cur)
            if cur>before-0.5:break
        links=[]
        for ei in sorted(self.chosen):links+=self.out_links[ei]
        return {'nodes':self.X.tolist(),'links':[list(x) for x in links],'peaks':list(range(self.n_peaks))},self.objective(self.chosen,self.pn())[1]

def food(people, peaks, count, spacing):
    F = [tuple(p) for p in peaks]
    for x in people[np.argsort(-people[:, 2], kind="stable")]:
        if len(F) >= count:
            break
        if min(np.hypot(x[0] - a, x[1] - b) for a, b in F) > spacing:
            F.append((float(x[0]), float(x[1])))
    return np.array(F, float)


def grow(P, mu):
    """Tube-flow growth on a jittered triangular lattice (Tero et al.)."""
    k, rng = len(P), np.random.default_rng(1)
    pts = [(x, y) for r, y in enumerate(np.arange(-30, 31, 3 ** .5 / 2))
           for x in np.arange(-30 + (r % 2) / 2, 31, 1.0)]
    pts = np.clip(np.array(pts) + rng.uniform(-.25, .25, (len(pts), 2)), -30, 30)
    X = np.vstack([P, pts[cKDTree(P).query(pts)[0] > .5]])
    n = len(X)
    e = np.array(sorted({(min(a, b), max(a, b)) for t in Delaunay(X).simplices
                         for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}))
    L = np.hypot(*(X[e[:, 0]] - X[e[:, 1]]).T)
    e, L = e[L < 2.5], L[L < 2.5]
    D, (i, j), g = 1 + .01 * rng.standard_normal(len(e)), e.T, n - 1
    B = np.zeros((g, k))
    B[:k] = -3.0 / (k - 1)
    B[np.arange(k), np.arange(k)] = 3.0
    leak = coo_matrix((np.full(g, 1e-12), (range(g), range(g))), shape=(g, g))
    for _ in range(240):
        w = D / L
        A = coo_matrix((np.r_[-w, -w, w, w], (np.r_[i, j, i, j], np.r_[j, i, i, j])),
                       shape=(n, n)).tocsr()[:g, :g]
        p = np.zeros((n, k))
        p[:g] = splu((A + leak).tocsc()).solve(B)
        q = np.abs(w[:, None] * (p[i] - p[j])) ** mu
        D = D + 0.5 * ((q / (1 + q)).mean(axis=1) - D)
    return X, e[D > 1e-3].tolist()


def design(people, peaks):
    pop_m = people[:, 2].sum() / 1e6
    dense = float(people[people[:, 2] > 5000, 2].sum() / people[:, 2].sum())
    count = int(min(240, max(110, 100 + 5 * pop_m + 20 * dense)))
    spacing = 1.4 - 0.3 * dense
    mu = 1.85 - 0.25 * dense
    TARGET[0] = min(0.79, 0.64 + 0.12 * dense + 0.01 * pop_m)
    P = food(people, peaks, count, spacing)
    X, links = grow(P, mu)
    opt = Opt(X, links, people, len(peaks), len(P))
    return opt.run()


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    people = np.array(city["people"], float)
    peaks = [tuple(p) for p in city["peaks"]]
    network, _ = design(people, peaks)
    json.dump(network, open(sys.argv[2], "w"))
