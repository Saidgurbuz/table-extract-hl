m='edge'
g=enumerate
f=zip
A0=True
F='i'
M='B'
Q=min
J=int
U='f'
R=max
H=abs
E=None
B=len
import numpy as D
j=D.flatnonzero
K=D.where
N=D.arange
W=D.zeros
O=D.bincount
d=D.pad
G=D.diff
AB=D.sort
P=D.r_
y=D.add
L=D.minimum
AO=D.column_stack
Z=D.median
z=D.array
x=D.searchsorted
T=D.maximum
h=D.linspace
A1=D.argsort
AC=D.cumsum
q=D.quantile
V=D.clip
u=D.min
AD=D.sum
S=D.rint
e=D.mean
def X(R,a=1):
 C=R.shape[1]+1;S=j(G(d(R,((0,0),(1,1))),1,1));E,F=S[::2],S[1::2];U=E+z([[-C],[C]]);M=x(E,U+1)-1;b,H=K((M>=0)&(U<F[M]+a));P=M[b,H];A=N(B(E))
 while(A[H]!=A[P]).any():L.at(A,T(A[H],A[P]),L(A[H],A[P]));A=A[A]
 V,Q=D.unique(A,return_inverse=A0);X,c=divmod(E,C);Y=W((B(V),3),J);T.at(Y,Q,D.c_[C-c,F%C,X+1]);I,e,f=Y.T;I=C-I;Z=X[V];g=O(Q,F-E);return(I,Z,e-I,f-Z,g),D.repeat(Q,F-E)
def n(A):return d(A.cumsum(1,dtype=F).cumsum(0,dtype=F),((1,0),(1,0)))
def Y(C,A):B=d(C,((0,0),(A+1,A)),m).cumsum(1,dtype=U);return(B[:,2*A+1:]-B[:,:-2*A-1])/(2*A+1)
def a(B,A):return Y(Y(B,A).T,A).T
def i(B,P=1,I=0):
 for J in(I,-I):
  C,L=B.shape;O=R(1,round(P*C));A=(N(O,dtype=U)+.5)*(C/O)-.5
  if J==0:A=A.clip(0,C-1);D=A.astype(F);G=B[D].astype(U);B=(G+(B[(D+1).clip(max=C-1)]-G)*(A-D.astype(U))[:,E]).T
  else:H=N(L);A=A[:,E]-J*(H-L/2);D=A.clip(0,C-1).astype(F);G=B[D,H].astype(U);B=K((A<0)|(A>=C),255,G+(B[(D+1).clip(max=C-1),H]-G)*(A-D)).T
 return B.astype(M)
def o(A):
 if Q(A.shape)<24:return A
 I=[]
 for(J,L)in((A,1),(A.T,-1)):K=B(J.T);D=G(y.reduceat(J,N(24)*K//24,1,dtype=U),1,0);I.append((D,(N(24)-11.5)*K*L/1375,(D*D).sum()+1))
 def C(G):
  C=0
  for(A,H,J)in I:K=N(B(A))[:,E]-S(G*H).astype(F);D=A[K.clip(0,B(A)-1),N(24)].sum(1);C+=(D*D).sum()/J
  return C
 H=R(h(-4,4,17),key=C)
 if not H or C(H)<1.23*C(0):return A
 return i(A,1,R(H+h(-.35,.35,11),key=C)/57.3)
def p(E):
 V=O(E.ravel(),minlength=256)/E.size;Q=V.cumsum();W=(V*N(256)).cumsum();K=E<=((W-W[-1]*Q)**2/(Q*(1-Q)+1e-09)).argmax();(f,g,F,A,L),S=X(K);G=(L>=5)&(F>=2)&(A>=2)&(T(F,A)<80)
 def b(A,F):
  def C(A):return Y(A[::B(A)//128+1],F).std()
  D,E=C(A),C(A.T);return(D-E)/(D+E+.01)
 U=A[G]-F[G];c=D.sign(U).sum()/(1+(U!=0).sum());d=U.sum()/(1+(A[G]+F[G]).sum());M=-J(b(E,10)+1.2*c-2.65*d<-.01)
 if M:F,A=A,F
 C=R(4,J(q(P[A[G],10],.6)));K[K]=((F<5*C)&(A<2.4*C)&(L>.018*C*C))[S];E=D.rot90(E,M).copy();Z=a(E,C);I=(H(E-Z)>40)&(Z<176)
 if I.any():(e,e,F,A,L),S=X(I);I[I]=((F<5*C)&(A<2.4*C)&(L>R(3,.028*C*C)))[S]
 return M,E,D.rot90(K,M)|I,C
def I(E,A):
 B=d(E,((0,0),(A//2,(A-1)//2)),m);D=1
 while A>1:C=Q(D,A-1);B=B[:,C:]&B[:,:-C];D+=C;A-=C
 return B
def s(A,B):C=H(G(A.astype('h'),axis=0,prepend=A[:1]))>7;return I(C,R(6,J(B*1.1)))
def AE(A,D,C):return A[(D[:,E]+N(C)-C//2).clip(0,B(A)-1)]
def A3(A,B,C):return G(G(A[D.ix_(B,C)],1,1),1,0)
def k(E,F):
 H,I=B(F),B(E.T);A=W((2*H-1,2*I-1),M);A[::2,::2]=1;A[1::2,::2]=E>0;A[::2,1::2]=F>0;G=[]
 for(J,K,C,D,L)in f(*X(A,0)[0]):
  if 4<4*L>=3*C*D+C+D-9:G.append((K//2,J//2,D//2+1,C//2+1))
 return G
def t(L,C,D):
 F=[]
 for E in L:
  N=(E+2*I(E,C*4)).sum(1)/R(1,E.any(0).sum());A=K(N>.5)[0];A=A[G(P[-C,A])>C*.7]
  if B(A)<2 or G(A).max()>(6*C if B(A)==2 else 3*Z(G(A)))or D[A[-1],-1]-D[A[0],-1]<.99*D[-1,-1]:return
  F.append(A);D=D.T
 J=[]
 for(E,O,H)in f(L,F,F[::-1]):
  M=~I(~AE(E,O,R(3,C//2)).any(1),C)
  if M[[0,-1],H[0]:H[-1]].mean(1).min()<.78:return
  J.append(y.reduceat(M,H,1)[1:-1,:-1]<G(H)*.73)
 if all(not B(A)or A.mean(1).max()<.88 for A in J):return F,J
def r(a,A8,C,V):
 F,f=B(a)-1,B(a.T)-1;k=A8.sum(1)/f;l=G(a[:,-1])/f;X=G(a[:,-1]-a[:,f//6])/(f-f//6)if V else l
 if V and X.mean()<.024:X=l
 def y(B,E):A=Q(J(E*C),(F-1)//2);return D.convolve(B,D.ones(2*A+1)/(2*A+1),'same')
 A9=.002 if V else .011;v=j(X>A9);g=W(F);g[(v[:-1]+v[1:]+1)//2]=G(v)/C;h=2.5*T(0,k-.16)-y(L(X*20,1),.42 if V else .13);h+=L(g,1)*.55;Y=j(G(h));A0=h[Y]<h[Y+1];Y=((Y[1:]+Y[:-1]+2)//2)[A0[:-1]&~A0[1:]];A2=D.ones(F,M);A3=[]
 for A in Y[A1(-h[Y])]:
  if A2[A]and Q(A,F-A)>.45*C:A3.append(A);A4=J(.87*C);A2[R(0,A-A4):A+A4+1]=0
 A=AB(z(A3,dtype=J));m=P[0,A,F];b=G(m)/C;c=G(a[m,-1])/C**2;n=k[A];O=n>.36;I=N(B(A));o,p=b[:-1],b[1:];S=[A*0+V,A/C,(F-A)/C,A/F,I,B(A)-I,I*0+C,n,I*0+O.sum(),I*0+O.sum()/(B(A)+.1),AC(O),O.sum()-AC(O),k[m[:-2]],k[m[2:]%F],L(o,p),T(o,p),o,p,c[:-1],c[1:],L(c[:-1],c[1:]),c[:-1]/o,c[1:]/p]
 for(A5,AA)in((X,.003),(l,.015),(X,.04)):w=j(A5>AA);q=x(w,A);r=P[-1,w,F];A6=(A-r[q])/C;A7=(r[q+1]-A)/C;d=A6+A7;S.extend([d,L(A6,A7),d/(Z(d)+.1)if B(d)else d,q/C,(B(w)-q)/C,y(A5,.25)[A]*100])
 i=g[A]>(1.1 if V else .5);AD=O.sum()>i.sum()*(.23 if V else .52);S.extend([g[A],O.sum()/(i.sum()+.5)+I*0,I*0+i.sum(),K(AD,O,i)])
 if B(A):
  s=H(A[:,E]-A)/C
  for r in(n>.4,i):S.append(u(K((s>0)&r,s,500),1))
  for t in(g[A],n,d):S.append(D.max(K((s>0)&(s<2.2),t,0),1))
  for t in(b[:-1],b[1:]):S.extend([e(H(b[:,E]-t)<.23,0),H(t-Z(b))])
 else:S.extend([A]*9)
 S.extend([I*0+X.mean()*100,I*0+l.mean()*100]);return A,z(S,dtype=U).T
def v(I,c,R):
 s=[r(I,c[0],R,0),r(I.T,c[1],R,1)]
 for(t,(A,S))in g(s):
  A4,d=s[1-t];V=P[0,A4[d[:,44]>0]];A5=P[0,A];M=A3(I,P[A5,B(I)-1],P[V,B(I.T)-1])/R**2;W=M>.1;X,v=W[:-1],W[1:];a=(X&v).sum(1);O=W.sum(1);F=[a,a/(1+(X|v).sum(1)),M[:-1,0],M[1:,0],M[:-1,-1],M[1:,-1],O[:-1],O[1:],O[:-1]/B(V),O[1:]/B(V),0*A+W.mean(),0*A+W[:,0].mean(),0*A+B(V),0*A+Z(O),0*A+M[:,0].mean()];f=B(I)-1;w=G(G(I[:,P[V,B(I.T)-1]],1,1),1,0)>0;x=N(f)[:,E];h=(A[:,E]-1-T.accumulate(K(w,x,-f))[A-1])/R;i=(L.accumulate(K(w,x,2*f)[::-1])[::-1][A]-A[:,E])/R;y=h+i
  for A6 in(.22,.5,.85,1.2,2.2,4.):F.append((y<A6).sum(1)/(a+1))
  for C in(h,i,y):F.extend([u(C,1),AB(C,1)[:,Q(1,B(V)-1)],e(C.clip(0,3),1),C[:,0],C[:,-1]])
  if B(A):
   z=H(A[:,E]-A)
   for C in(a,S[:,23],O[1:]):F.extend([D.max(K((z>0)&(z<R*3.5),C,0),1),e(H(C[:,E]-C)<.24,1)])
  else:F.extend([A]*6)
  b=c[1-t].sum(0).astype(U)[:,E];j=b[A,0];F.extend([j,A*0+b.mean(),A*0+b.max()])
  for A7 in(.38,2.5):X=AE(b,A,J(A7*R)*2+1);k,l=X.min(1).ravel(),X.max(1).ravel();F.extend([k,l,l-k,l-j,j-k])
  for C in(M.max(1),M.sum(1)/(O+.2),M[:,0]/(.02+M.sum(1))):A0,A1=C[:-1],C[1:];F.extend([A0,A1,L(A0,A1)])
  for C in(h,i):m=C-C.min(1)[:,E]<.26;F.extend([m.sum(1),m.mean(1),m.sum(1)/((C<8).sum(1)+.01)])
  n,o=S[:,16],S[:,17];A2=P[n,o[-1:]]
  for C in[n,o,n+o]:F.extend([AD(H(A2[:,E]-C)<.42,0),H(C-Z(A2))if B(C)else C])
  for Y in(S[:,41],S[:,24],L(S[:,21],S[:,22]),O[1:]):
   if B(Y):p=Y-Y[:,E];F.extend([AD(p<0,1),e(p<0,1),e(H(p)<.25,1),Y/(q(Y,.75)+.01)])
   else:F.extend([A]*4)
  F.extend([0*A+d[:,7].sum(),0*A+(d[:,7]>.36).sum(),0*A+D.std(O),0*A+W[-1].mean(),0*A+e(G(P[V,B(I.T)-1]))/R]);yield(A,AO((S,*F)).astype(U));I=I.T
def w(AP,Ac,M,g,J,o,Ad):
 Y=B(AP)-1;V,h=B(M)-1,B(g)-1;A1=G(G(AP[:,g],1,1),1,0)
 def A2(A,B=y):return B.reduceat(A,M[:-1],0)
 def p(A):return D.vstack((W((1,h)),AC(A,0)))
 def AF(A,B):return AE(A,B,R(3,J//2)).max(1)
 i=A2(A1)/J**2;I=i>.07;AQ=N(Y)[:,E];A3=A2(K(A1>0,AQ,Y),L);A4=A2(K(A1>0,AQ,-1),T)+1;q=L.accumulate(K(I,A3,2*Y)[::-1],axis=0)[::-1];j=T.accumulate(K(I,A4,-Y),axis=0);AR=G(g);S=AF(y.reduceat(Ac,g[:-1],1),M[1:-1])/AR;AS=S.mean(1);k=(q[1:]-j[:-1])/J;Ae=AF(A1,M[1:-1])/J;A,F=D.triu_indices(V+1,2);AG=p(I);r=p(S>.7);AT=p((k>1.25)&I[:-1]&I[1:]);AU=F-A<=35;A,F=A[AU],F[AU];Z=AG[F]-AG[A];AH,C=K(((r[F-1]==r[A])|((F-A)[:,E]<=3))&((Z<=3)|(AT[F-1]==AT[A])|o&(Z<6))&((Z>0)|((F-A)[:,E]<=3)));A,F=A[AH],F[AH];Q=F-A;l=Z[AH,C];X=(M[F]-M[A])/J;a=(q[A,C]-M[A])/J;b=(M[F]-j[F-1,C])/J;O=[o+0*A,A,C,F,V-F,h-C,A/V,C/h,Q,Q/V,0*A+V,0*A+h,X,AR[C]/J,a,b,H(a-b),H(a-b)/X,L(a,b),l,l/Q,AG[-1,C]/V,i[A,C],i[F-1,C]]
 def c(D):B=p(D);return B[F,C]-B[A,C]
 def s(D):B=p(D);return B[F-1,C]-B[A,C]
 def AV(D):B=d(D,((1,1),(0,0)));O.extend([B[A,C],B[F,C],L(B[A,C],B[F,C])])
 Af=c(i);O.append(c(i**2)/(Af**2+.001))
 for AI in(S,k):AV(AI)
 for AI in(S,Ae,k<.5,k>2,k.clip(0,4)):O.append(s(AI)/(Q-1))
 AW=D.broadcast_to(AS[:,E],S.shape);AV(AW);O.extend([s(AW-S)/(Q-1)+1,S.max(0,initial=0)[C],S.sum(0)[C],S.sum(1)[A],S.sum(1)[F-2],s(S)]);AJ=AF(Ad,g[1:-1]).T;AJ=AO((W(Y),AJ,W(Y)));AK=A2(AJ)/G(M)[:,E]
 for AL in(AK[:,:-1],AK[:,1:]):O.extend([c(AL)/Q,AL[A,C],AL[F-1,C]])
 t=I.sum(1);AX=K(I,(A4+A3-M[:-1,E]-M[1:,E])/J,0);f=I.sum(0);AY=d(I,((1,1),(0,0)));O.extend([(X-a-b).clip(0),AY[A,C],AY[F+1,C]]);Ag=(M[:-1]+M[1:])/2;A5=(q[A,C]+j[F-1,C])/2;Ah=AX.sum(1)[:,E]-AX;A6=Ah/(t[:,E]-I+.01)*J/2+Ag[:,E];u=H(A5-A6[A,C])/J;v=H(A5-A6[F-1,C])/J;O.extend([u,v,L(u,v),H(u-v),L(u,v)/X,A*0+I.mean(),A*0+i.mean(),f[C]/(f.max()+.1),X/Q,a/(1+X/Q),b/(1+X/Q),A*0+J])
 for(w,A7,Ai)in[(A3-M[:-1,E],A,a),(M[1:,E]-A4,F-1,b),((A4+A3)/2,A,A5/J)]:w=w/J;A8=AB(K(I,w,Y),1)[N(V),T(0,t-1)//2];m=(H(w-A8[:,E])<.35)&I;O.extend([A8[A7],H(Ai-A8[A7]),m.mean(1)[A7],m.mean(0)[C],c(m)/Q,(m.sum(1)/(t+.1))[A7],A*0+m.sum()/(I.sum()+.1),c(m),c(H(w-A8[:,E])*I)])
 AM=(f==1)&I[0];A9=P[False,I[0],False];AZ=~A9[:-2]&~A9[2:];O.extend([A9[C],A9[C+2],AM[C],0*A+AM.mean(),0*A+(AM&AZ).sum(),AZ[C]]);n=AK.mean(0);O.extend([n[C],n[C+1],T.accumulate(n)[C],C<n.argmax(),n.mean()+0*A]);r=n[1:-1]if o else AS;x=P[r>.55,A0].argmax()+1;q,j=(C,C+1)if o else(A,F);AA=(I.T if o else I)[:x];O.extend([A*0+x,j<=x,q<x,j==x,A*0+AD(r>.55),A*0+AA.mean(),A*0+AA.size-AA.sum(),A*0+(AA.sum(0)==0).sum(),f[C]+Q-l,f[C]-l,V-f[C]+A*0,V-f[C]-Q+l]);AN=H(2*A5-A6[A,C]-A6[F-1,C])/J;O.extend([AN,AN/X,L(u,v)/(AN+.25)]);Aa=d(I,((0,0),(1,1)))
 for Ab in(Aa[:,:-2],Aa[:,2:]):Z=c(Ab);O.extend([Z,Z/Q,Z-l+Q,c(Ab&I)])
 O.extend([T(a,b)/X,s(k<.12),s(S>.22),0*A+Y/J/V,0*A+e(G(g))/J,0*A+D.std(G(M))/J,t[A]/h,t[F-1]/h]);return A,F,C,z(O,dtype=U).T
def A2(A):
 if Q(A.shape)<4:return A
 D=G(A[::4].astype('h'));E=G(D);I=Z(H(E))
 if I>8:F=a(A,1);return K(H(A-F)>29,A,F).astype(M)
 B=E.std()/(D.std()+.001)
 if 0<B<1.29:C=A.astype(U);J=C+(2 if B>1.18 else Q(14,7/B**2))*(C-a(C,1));return J.clip(0,255).astype(M)
 return A
def b(A):return V(S(27*D.log1p(A.clip(0)*15)),0,255).astype(M)
def c(G,A):
 D=b(G);C=W((B(A),B(D)),dtype=M)
 for F in(6,4,2,0):C=2*C+(D[:,A[:,F]].T>A[:,F+1,E])
 return A[:,8:].view('b')[N(B(A))[:,E],C].sum(0)
def A4(F):
 L=[];M=[list(v(A,B,C))for(A,B,C)in F];O=F[0][0].shape
 for A in range(2):
  G,I=M[0][A];W=F[0][2];Q=1+2*A;S=c(I,l)*(4/3)+Q;X=S-3*A*(I[:,44]==0);D=[]
  for(Y,(Z,a,a))in f(M[1:],F[1:]):
   T,d=Y[A]
   if B(T)and B(G):e=c(d,l)*(4/3)+Q;J=H(T[:,E]*O[A]/Z.shape[A]-G);U=J.argmin(0);g=(J.min(0)<W)&(J.argmin(1)[U]==N(B(G)));D.append(K(g,e[U],-15).clip(-30,30))
  C=X+sum(D)/R(1,B(D))
  if B(C):h=b(I[:,[0,44,94,63,141,16,110,124,46,34,119,96]])@[1,-4,-6,4,-5,-10,2,-6,3,3,-4,-2]/100-S*.175-(u(D,0)if D else 0)*.11-C.max(initial=-100)*.06+(C>0).sum()*.097+16.74;C=C+(H(C)<23)*V(h,-13,13)
  L.append(P[0,G[C>0],O[A]-1])
 return L
def A5(Y,Z,a):
 P=[]
 for(E,(T,U))in g(((Z,a),(a,Z))):
  d,e=B(T),B(U);f=W((d-1,e-1))
  for(h,(F,i,p))in g(Y):
   F=F.T if E else F;j=S(T*(F.shape[0]-1)/T[-1]).astype(J);l=S(U*(F.shape[1]-1)/U[-1]).astype(J)
   if Q(G(j).min(),G(l).min())==0:continue
   I,M,K,A=w(F,i[E],j,l,p,E,i[1-E]);m=(I*d+M)*e+K;L=c(A,A7)*1.6-(7 if E else 9)
   if E and not h:L+=12*((A[:,72]>.81)&(A[:,81]<.75)&(A[:,105]>0)&(A[:,104]<=3)&(A[:,19]<=1))
   if not h:L+=18*E*(A[:,109]<.5)-18*E*(A[:,72]<.4);q=I,M,K;r=L;n=W(B(L));s=m;t=A
   else:y,u,v=D.intersect1d(s,m,return_indices=A0,assume_unique=A0);n[u]+=L[v].clip(-40,40)
  o=n/R(B(Y)-1,1);C=r+o;I,M,K=q
  if B(C):x=b(t[:,[116,8,77,50,71,23,91,27,108,126,94,65]])@[-4,7,9,2,-13,-3,2,-7,3,4,-3,9]/100-C*.383+O(I,C>0)[I]*1.7+O(K,C>0)[K]*1.038-o*.114-18.34;C=C+(H(C)<23)*V(x,-15,15)
  for N in A1(-C):
   if C[N]<0:break
   X=f[I[N]:M[N],K[N]]
   if not X.any():X[:]=1;X[-1]=-1
  P.append(f[:-1])
 return k(P[0],P[1].T)
def predict(A,I=E):
 A=A2(o(A));D=[]
 for E in(1,.6,1.3):
  F,G,N,H=p(A if E==1 else i(A,E));J=[s(A,H)for A in(G,G.T)];K=n(N)
  if E==1:
   if I:I(G)
   L=t(J,H,K)
   if L:(B,C),(O,P)=L;return F,B,C,k(O,P.T)
   M=F
  if F==M:D.append((K,J,H))
 B,C=A4(D);return M,B,C,A5(D,B,C)
from base64 import b85decode as C
from lzma import decompress as A6
A=D.frombuffer(A6(C(b'002M$0RR90|NsC0{{R7LIi_JY$gE{Vr?MMiGj@gP|BfKLa7sz@44I5Mpu@`hv0E28K0hX1AgRG$XiJ_f&T=x1gGi&kodAMI9RTyo`zqVKdbz|LAY3N=olR8uV1g|ZH>tJ*L}+4a`@dP_F}VyYk{;l)wawT+Utz;}ZnyF4#%Jth)7t?^Cp}&WO5)E>@}&{d@7wcnyo=l&;1qXVE|E33*l%UYl|Bd!FymRq`Wja9T4e|rVH|%dg7SE4F8e$~;-BiGkKpkjNbz8bmG0sz$yXs($+TcJKlrz(MQIbVTNpjlG#QxrRL$kd-{3dWR1fVlN&$(t+!1G>u)2XUHRi}Unnb+aavdD3ipu!K8%5aLQM^+C#4rU$N{LsOJH*iEK+wjOjx|SW@y(TBnf)%3kp)#@NzBcT60fMgtemEub?VEV0kuSr^`A`UY$sdY!D*=TH{`1!W{I6QmTa?#5w_?yz)@XCrm9AAwrNlLr*E;!@{YCKKc0cP;qyT1W?ptoh<?)dTO(Y{e=C78o2GFTh${9Iq0b)V+2s@oC~~b2*9BL(R_SJPqLc7W;Vv;cS7zkz8@M+HXZdX6JuCArCVeBQbdP?a*tR?FT)Ph{5qjJyn`_zWM4>$mH8rlvYUlzc6^SrmKbquG{JU2J?x4Yu)W(9QeN`^zKS(c5C74ToF%flz=5&WgG+=<rNv3iiYlON_CSfpcN{dzO(qCXUYMd(nk0U3!5$ZM95XvIljXo!&OgRvNEqJ89?<62L&m+X2BZ-)d#<^QLd7!ZV>3KNmUNKHcyYY^Ae-!8!g-1h={X^@tw}hGD`IvSE(Ud|ojhmZYB1ut%8N+hh;E~{2qvNw3KhKOsT3pOv;G|^1n0Bhg+jXm_ioozIUrSNz$KPNKB`%)k2d(wMFdd2SH}%{xAsIfsBDIJRfnGIM_la4V;v_Ui+q;hXweV$`%%Z#-%((@doV@(iqb2p!3!`G;Fc#b`bZcF<@qIP07-PWxCHd<v9YPUg3%UuFgn>jGR@eO{fSaPWm{$uaz?V?Vl_DOfptJ~00f8!<1496K;^woJpS=^>L^wrSVl<>HgY-5aUE>?s1nl@^w-0`XVS(>FCp!%rVvnFD*MC8zhGWjbFv9?W)U(rZLl{X^1cj%B!;^9mnnI1eXgxyqy^IX~s1@oqR<STCnO1(9&fFK(0Fc0y*fKoqsTVyaKl_g96fHjmzF>WC9Q1X<Ht$wHO0%M=ZT=h;ZUmaZ1lB%MBne*Ds_gG7*UhT_p-|~^5yCWyIq9wZ>89~MsN(=B*u7x*pPF+}w|ajx%cPcWGO>YvbV<{t@4upj=lZ)u$PMK($|g97=QhS{!av^oc4K^u-}s=GUv2b#66YG=!I7ObtwZK>CrI-Kx!lssvqbg&lB#3j@-<A}mhf2E_X>CQPZ^2%9$bOq=QxUtXj2#)mu*e-Z1l#xm^AnAJyfZ~k@(OT;lk#kg7ofO;to>m3JVxT>VF!%Iq4M53S>2GW)RoRwTz-8cT^XG?JIF=o+(HpYgR_<E}l$9P{q)bNZ-pnYrFWzZ+qg5b}AhZ7D2>4#bC$E<gZb@jBmp2$K<v)z1vjNmjh8iijb&fdYP4jup>8~fsb3$=X@Xbi&MgB8`yE0{Cz}yZs8P0pNWEnpfWQcF@;;!++%o$91UcT9~;E;B3Z{i`e2I2o9Z16^*&N0Q=jw48(5P^_dOYlK8VYyZGLsYAlC0nLz@ZTsJ%qK?=5!7Q+_t;wc5uwT`a61%EOj1$aIzJCAq0TwkVTrid|_#$g%s{U9YJDd8BV3L<rs2xDgD`K(Zt@$fbO=m*T0<$%M&I+UO};9p-W)F`Av)ogCqzMYn-LS@)DrvpYKBqbGV_83bP{I#2%?M)n^H9kl~(1e-Ed>lt1uTjq0SaUdJ~o(45hV+_q;k_`!?-uL;d>N}9>byo^dNx$*B1A8dd{h}zdwaVvY0kI&t_Io_XrNi6?QBKxQps<qyM;so{1fry=b<UTxMuz?JvMOYh&jJ*D;R=Vf9jWV*r82(1cIW|U-H$sR0bHIj{M!k9e-_4e6y!&P4HQ;qD^X$zm9lAuWykdi0?9G-Qiz>GI}>dUE5|+|2LvDlR^MjKotCT4!lyI!P#u`9l27B2!U@{`>2~{av6mb@em^3&Zl=k4)K-9?o){4h1>k}iq?a|?SzJ>vA1lD{k>$H^jbajNsiIT4iDK9grlqZ3&`SwQORMNOY&kwLzK-)D@SzQ6g|foO1CIPcUjuZaRb@n_Hbh;xp~E6uf5b^KfJrBRO?i>qhu5^O&5nXjNAfQ!27GY`Zc~m7uwP?aM6Iu4b}RMuzGv*{fdd!tO`88dEBoA9h}2fBtJwRtX|jeffV~zTxM3!bR4mmFJcaT0-AoY;&oyPPrLqsB@6NZ~Iwy9v0(g);?5Z+8%_QrzRPOac4*L2wrV5lXQ!!^(15-qwepW?659h@#^UW43qhK7dd~M6MQwyZuJfjM+R)TxZN^%3Hl|-E5vSr6>P>_7R;g;hG#+B#06Rl}!=wj@~lWDb0EEAyw9LlSpLVrN^C@JeHo+FdM8kRc9akz0Z<!Z5_`q4P*aBwrUaz$R#d82{#27hj&faeBw$S1faE0MWVPQ9&k_yQxZ!ZySY?|{Nt=W@LFb@1cM(~$B`{Mg_O*?ok>;O4aoiY611N}-Y$DJ(bn=U=WrlCzmXqZ(3urkIh%sdHT4XfbG*H2kfPuyy)`A7v1j0oet;X04Cw;_i%ISe{yQzvOuy<y^{Uz2gO>>xdQwKUj`u7OFddLlj#tewZm3k?TY`@uMA7cDQmCgb89*V~3l)2;<>|Kmk)72>~+Hw7ZDe@E@}h+_(#xEGZg9T#Dg56&4f4&KH_*3IVLS?kw$003RAEWSh|$M7;0;x77*=dLrN5xzol>&jxWAX5xz;2FN83azT^8M%dTGL&xQ^;_J7g$U>buJ=SgNMk~P}@`u)syeAr+=;|+`Y|E;~XagBYm}l32nWeuyf15^B?^+UpE|xgnxH({mR3<T~v%gOjHDam-9xVI?EaZ$~`?YGwyv@%mv+Vn)$xmH-F;(UtT>KT9yPBto<BlLns=EIB4AtZ!XLswGM`5l(D+~`A(JAxe%m>#t@2TufbLiF4!?+vUK)Og_ZnG)5m`JH|ROQXIFQO`<howrQfXrz>G;Si4=GhpdP=N5OpbJptkrzUaCRYgl^xgNOm=}v(cUTx>f@6lQvVL=T<I$)wsku^Uxg0c}7ctqsfeHJg{7^sNyRD4n-qhtBiYFWVSMyYNwrgtX*&}xKNX#GHYSx$#4US&31wH_<4f}6L(cC<Y1qyW#g%5q^?;T%C8iLi!hMo@6R`x+K7;U7YsoH{m<IUX}(lRifpF36=AL(%=T{4?Bu`_B9#|ckF=)^YSrPM`{N{xQh=!>(^Q9&N=YI{<tUbTb7YwG9ERDbT7Dwmsni$77TW;u$8X^hdOyV%JaXbM^gH%1sbe_g)Y#q1f*8V+`a5H?t+qanM);?pKx_!abQ3ar_QG?6JiV#KGIb&I`@z!hcwl*J52hbybEN9K8X9OCDDCVyZd&H$R9j4n-OM+$EQv{i(&D}Vb^bEfmh>=NX_ntQ@d2|o3WcUHasCnEmA8je&<=%DEV{c>>Es}mJ^DusPrp~ZWHwU|N3qZtaD43JYcxJ02e9V{l1UA2I$tNHNHSc~sOIVg++vx?5?6ZpG1tkdTkDEa(fm?e&$Q0!am>m$u4hfx_zo$VS-mSmH0JI_ge;KJ{tP+k|P)|GNB+$*d5MSAacI3;B5sOpCUzt#};ykD>2#Q%CVLF!PP&&_2{{zEzOpkGx$#gbode!%R*)EA2jdI6{%Uhrrjnl$fa9f3OA;3JBgvQK4#K^h8~2PmTzxo)IcF=$@)@;Iu4Cd%rk?#(`yWcmfTI~MzSbaA<DL{6wST8n2`r7Z$r&|8>Br!%QPtJ29#X(?ByS-e`_-nd;#Nqjdh%7i(8JO@USCeC+Xy07kNg;B?k3sa_K)E&cl#>hDFXv`1vKNl9R4!|(WEzekV!Gge9NjP4d)Qw;7r!_sn!92_(=5Co+^>akD-)Kwa<Dg|3WpgTjdr63z6|)t<-#RL0<$4M~Wd{t<dc+nb`(&;S>csQ>tZ55IFtao8zzTECJ;n4Q2{Tsyk6_3-SkTVGRKex!gH)_98zA%13-8a^3~^AY;8umeKdyrE{PdiDhqmVO%vaPczgRl{Pm7Y%fcRxm`Re?^zaR')),dtype=M).reshape(24,-1).T
l,A7=A[:117],A[117:]
