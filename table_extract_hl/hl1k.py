from numpy import*
L,A,D,W,R=len,add.reduceat,diff,where,roll
def predict(x):
 x=255-int16(x)
 f=lambda a:std(A(a,r_[:L(a):21]))
 k=-int(f(x)>f(x.T))
 x=rot90(x,k)
 b=x>75
 def E(a,i):
  for k in(1,-2,4,-3):a=a&R(a,k,i)
  return a
 d=lambda i:E(~E(b,i),i)
 c=b&d(0)&d(1)
 def g(c,a,t,w):
  i=W(c.mean(1)>t)[0]
  v=D(i)
  s=w or clip(L(i)/(1+sum(v>1)),5,17)
  q=(i[1:]-v//2)[v>(s*.8+2 if w else percentile(r_[6,v[v>1]],74)*.67)]
  e=E(abs(a-R(a,1,0))>(w or 9),1)
  u=W(e.mean(1)>.31)[0]
  u=u[D(r_[-s,u])>s*.8]
  j=r_[i,u]
  if L(u):u=u[(u>j.min()+s)&(u<j.max()-s)]
  return s,(r_[0,u,L(a)],e[u]|e[u+1]|e[u+2])if L(u)*4>L(q)+2 else(r_[0,q,L(a)],e[:0])
 s,(y,r)=g(c,x,c.mean()*.3,0)
 _,(z,h)=g(c[L(c)//4:].T,x.T,.002,s)
 m=arange(L(y)*L(z)).reshape(L(y),-1)
 p=[]
 for v,e,u in(m,r,z),(m.T,h,y):
  for i,j in zip(*W(A(e,u[:-1],1)<D(u)*.1)):v[v==v[i+1,j]]=v[i,j]
 for l,n in zip(*unique(m,0,0,1)):
  if n>1:
   i,j=W(m==l)
   h=ptp(i)+1
   if h*(ptp(j)+1)==n:p+=[(i[0],j[0],h,n//h)]
 return k,y,z,p
