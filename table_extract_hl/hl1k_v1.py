from numpy import*
D,W,R=diff,where,roll
def predict(x):
 x=255-int16(x)
 f=lambda a:std(add.reduceat(a,r_[:len(a):21]))
 k=-int(f(x)>f(x.T))
 x=rot90(x,k)
 b=x>90
 def E(a,i):
  for k in(1,-2,4,-3):a=a&R(a,k,i)
  return a
 d=lambda i:E(~E(b,i),i)
 c=b&d(0)&d(1)
 s=clip(percentile(r_[9,D(W(D(r_[0,c.mean(1)>.02,0]))[0])[::2]],75),5,17)
 def g(c,a,t,w):
  i=W(c.mean(1)>t)[0]
  q=((i[1:]+i[:-1]+1)//2)[D(i)>s*w+3]
  e=E(abs(a-R(a,1,0))>8,1)
  u=W(e.mean(1)>.29)[0]
  u=u[D(r_[-s,u])>s*.8]
  j=r_[i,u]
  if u.size:u=u[(u>j.min()+s*.9)&(u<j.max()-s*.9)]
  return (r_[0,u,len(a)],e[u]|e[u+1]|e[u+2])if len(u)*4>len(q)+2 else(r_[0,q,len(a)],e[:0])
 y,r=g(c,x,.013,.35)
 z,h=g(c[len(c)//4:].T,x.T,.002,.9)
 m=arange(len(y)*len(z)).reshape(len(y),-1)
 p=[]
 for v,e,u in(m,r,z),(m.T,h,y):
  for i,j in zip(*W(add.reduceat(e,u[:-1],1)<D(u)*.08)):v[v==v[i+1,j]]=v[i,j]
 for l,n in zip(*unique(m,0,0,1)):
  if n>1:
   i,j=W(m==l)
   h=ptp(i)+1
   if h*(ptp(j)+1)==n:p+=[(i[0],j[0],h,n//h)]
 return k,y,z,p
