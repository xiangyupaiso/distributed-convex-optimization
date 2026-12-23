"""从实验根目录以四进程启动。三法共用继承步长，复用法在外轮验收前刷新原始残差。"""
from control import Problem, Log, comm, solve, np


class Refresh(Problem):
    def poly(self, z, v):
        r, self.e = self.residual(z), self.apply(v)
        t = self.reduce(np.r_[self.groups(r*self.e), self.groups(self.e*self.e),
                              self.penalty(z,v), self.penalty(v,v)])
        a,b = np.split(t[:-2],2)
        return a/self.count, b/(2*self.count), t[-2], t[-1]/2

    def accept(self, z, step):
        self.r = self.r + step*self.e
        self.source = z

    def check(self, z, t=None, y=None):
        # 绝不使用递推的残差签发最终证书。外层每次验收都从 Xz-y 重算。
        self.source = None
        return super().check(z,t,y)


if __name__=="__main__":
    out = open("reuse.jsonl","x",encoding="utf-8") if comm.rank==0 else None
    for name in ("ml-100k","ml-1m"):
        with np.load("data/"+name+".npz") as arrays:
            p=Problem(arrays,"cpu")
            refresh=Refresh(arrays,"cpu")
        methods=["B1carry","B2carry","B2reuse"]
        for rep in range(1,4):
            for method in methods:
                reused=method=="B2reuse"
                prob=refresh if reused else p
                meta=dict(dataset=name,device="cpu",rep=rep,budget=60.,rho=10.,eta=8/np.sqrt(200))
                log=Log(prob,method,meta,1e-5,out)
                prob.start(60.)
                log(prob.zero,prob.loss(prob.zero).max(),.5*prob.share,0,0,0)
                prob.diagonal()
                prob.prep=prob.elapsed()
                solve(prob,"B2carry" if reused else method,log,rho=10.,reuse=reused)
            methods=methods[1:]+methods[:1]
    if out:
        out.close()
