D='edge'
f=enumerate
w=True
d=zip
F='i'
O='B'
P=min
S='f'
R=max
M=int
H=abs
E=None
A=len
import numpy as B
e=B.flatnonzero
J=B.where
K=B.arange
U=B.zeros
h=B.bincount
b=B.pad
G=B.diff
A5=B.sort
N=B.r_
u=B.add
L=B.minimum
AP=B.column_stack
W=B.median
j=B.array
y=B.searchsorted
V=B.maximum
I=B.linspace
z=B.convolve
A0=B.argsort
A6=B.cumsum
X=B.rint
x=B.mean
def a(Q,Z=1):
 D=Q.shape[1]+1;R=e(G(b(Q,((0,0),(1,1))),1,1));E,F=R[::2],R[1::2];S=E+j([[-D],[D]]);N=y(E,S+1)-1;a,H=J((N>=0)&(S<F[N]+Z));O=N[a,H];C=K(A(E))
 while(C[H]!=C[O]).any():L.at(C,V(C[H],C[O]),L(C[H],C[O]));C=C[C]
 T,P=B.unique(C,return_inverse=w);W,c=divmod(E,D);X=U((A(T),3),M);V.at(X,P,B.c_[D-c,F%D,W+1]);I,d,f=X.T;I=D-I;Y=W[T];g=h(P,F-E);return(I,Y,d-I,f-Y,g),B.repeat(P,F-E)
def k(A):return b(A.cumsum(1,dtype=F).cumsum(0,dtype=F),((1,0),(1,0)))
def Q(C,A):B=b(C,((0,0),(A+1,A)),D).cumsum(1,dtype=S);return(B[:,2*A+1:]-B[:,:-2*A-1])/(2*A+1)
def T(B,A):return Q(Q(B,A).T,A).T
def Z(B,P=1,I=0):
 for L in(I,-I):
  C,M=B.shape;N=R(1,round(P*C));A=(K(N,dtype=S)+.5)*(C/N)-.5
  if L==0:A=A.clip(0,C-1);D=A.astype(F);G=B[D].astype(S);B=(G+(B[(D+1).clip(max=C-1)]-G)*(A-D.astype(S))[:,E]).T
  else:H=K(M);A=A[:,E]-L*(H-M/2);D=A.clip(0,C-1).astype(F);G=B[D,H].astype(S);B=J((A<0)|(A>=C),255,G+(B[(D+1).clip(max=C-1),H]-G)*(A-D)).T
 return B.astype(O)
def l(B):
 if P(B.shape)<24:return B
 J=[]
 for(L,N)in((B,1),(B.T,-1)):M=A(L.T);D=G(u.reduceat(L,K(24)*M//24,1,dtype=S),1,0);J.append((D,(K(24)-11.5)*M*N/1375,(D*D).sum()+1))
 def C(G):
  C=0
  for(B,H,I)in J:L=K(A(B))[:,E]-X(G*H).astype(F);D=B[L.clip(0,A(B)-1),K(24)].sum(1);C+=(D*D).sum()/I
  return C
 H=R(I(-4,4,17),key=C)
 if not H or C(H)<1.23*C(0):return B
 return Z(B,1,R(H+I(-.35,.35,11),key=C)/57.3)
def m(E):
 W=h(E.ravel(),minlength=256)/E.size;P=W.cumsum();X=(W*K(256)).cumsum();J=E<=((X-X[-1]*P)**2/(P*(1-P)+1e-09)).argmax();(e,f,F,C,L),S=a(J);G=(L>=5)&(F>=2)&(C>=2)&(V(F,C)<80)
 def Z(B,F):
  def C(B):return Q(B[::A(B)//128+1],F).std()
  D,E=C(B),C(B.T);return(D-E)/(D+E+.01)
 U=C[G]-F[G];b=B.sign(U).sum()/(1+(U!=0).sum());c=U.sum()/(1+(C[G]+F[G]).sum());O=-M(Z(E,10)+1.2*b-2.65*c<-.01)
 if O:F,C=C,F
 D=R(4,M(B.quantile(N[C[G],10],.6)));J[J]=((F<5*D)&(C<2.4*D)&(L>.018*D*D))[S];E=B.rot90(E,O).copy();Y=T(E,D);I=(H(E-Y)>40)&(Y<176)
 if I.any():(d,d,F,C,L),S=a(I);I[I]=((F<5*D)&(C<2.4*D)&(L>R(3,.028*D*D)))[S]
 return O,E,B.rot90(J,O)|I,D
def c(F,A):
 B=b(F,((0,0),(A//2,(A-1)//2)),D);E=1
 while A>1:C=P(E,A-1);B=B[:,C:]&B[:,:-C];E+=C;A-=C
 return B
def n(A,B):C=H(G(A.astype('h'),axis=0,prepend=A[:1]))>7;return c(C,R(6,M(B*1.1)))
def v(B,D,C):return B[(D[:,E]+K(C)-C//2).clip(0,A(B)-1)]
def A1(A,C,D):return G(G(A[B.ix_(C,D)],1,1),1,0)
def g(E,F):
 H,I=A(F),A(E.T);B=U((2*H-1,2*I-1),O);B[::2,::2]=1;B[1::2,::2]=E>0;B[::2,1::2]=F>0;G=[]
 for(J,K,C,D,L)in d(*a(B,0)[0]):
  if 4<4*L>=3*C*D+C+D-9:G.append((K//2,J//2,D//2+1,C//2+1))
 return G
def p(K,C,D):
 F=[]
 for E in K:
  M=(E+2*c(E,C*4)).sum(1)/R(1,E.any(0).sum());B=J(M>.5)[0];B=B[G(N[-C,B])>C*.7]
  if A(B)<2 or G(B).max()>(6*C if A(B)==2 else 3*W(G(B)))or D[B[-1],-1]-D[B[0],-1]<.99*D[-1,-1]:return
  F.append(B);D=D.T
 I=[]
 for(E,O,H)in d(K,F,F[::-1]):
  L=~c(~v(E,O,R(3,C//2)).any(1),C)
  if L[[0,-1],H[0]:H[-1]].mean(1).min()<.78:return
  I.append(u.reduceat(L,H,1)[1:-1,:-1]<G(H)*.73)
 if all(not A(B)or B.mean(1).max()<.88 for B in I):return F,I
def o(a,AA,D,X):
 F,f=A(a)-1,A(a.T)-1;k=AA.sum(1)/f;l=G(a[:,-1])/f;Y=G(a[:,-1]-a[:,f//6])/(f-f//6)if X else l
 if X and Y.mean()<.024:Y=l
 def w(C,E):A=P(M(E*D),(F-1)//2);return z(C,B.ones(2*A+1)/(2*A+1),'same')
 AB=.002 if X else .011;u=e(Y>AB);g=U(F);g[(u[:-1]+u[1:]+1)//2]=G(u)/D;h=2.5*V(0,k-.16)-w(L(Y*20,1),.42 if X else .13);h+=L(g,1)*.55;Z=e(G(h));A1=h[Z]<h[Z+1];Z=((Z[1:]+Z[:-1]+2)//2)[A1[:-1]&~A1[1:]];A2=B.ones(F,O);A3=[]
 for C in Z[A0(-h[Z])]:
  if A2[C]and P(C,F-C)>.45*D:A3.append(C);A4=M(.87*D);A2[R(0,C-A4):C+A4+1]=0
 C=A5(j(A3,dtype=M));m=N[0,C,F];b=G(m)/D;c=G(a[m,-1])/D**2;n=k[C];Q=n>.36;I=K(A(C));o,p=b[:-1],b[1:];T=[C*0+X,C/D,(F-C)/D,C/F,I,A(C)-I,I*0+D,n,I*0+Q.sum(),I*0+Q.sum()/(A(C)+.1),A6(Q),Q.sum()-A6(Q),k[m[:-2]],k[m[2:]%F],L(o,p),V(o,p),o,p,c[:-1],c[1:],L(c[:-1],c[1:]),c[:-1]/o,c[1:]/p]
 for(A7,AC)in((Y,.003),(l,.015),(Y,.04)):v=e(A7>AC);q=y(v,C);r=N[-1,v,F];A8=(C-r[q])/D;A9=(r[q+1]-C)/D;d=A8+A9;T.extend([d,L(A8,A9),d/(W(d)+.1)if A(d)else d,q/D,(A(v)-q)/D,w(A7,.25)[C]*100])
 i=g[C]>(1.1 if X else .5);AD=Q.sum()>i.sum()*(.23 if X else .52);T.extend([g[C],Q.sum()/(i.sum()+.5)+I*0,I*0+i.sum(),J(AD,Q,i)])
 if A(C):
  s=H(C[:,E]-C)/D
  for r in(n>.4,i):T.append(B.min(J((s>0)&r,s,500),1))
  for t in(g[C],n,d):T.append(B.max(J((s>0)&(s<2.2),t,0),1))
  for t in(b[:-1],b[1:]):T.extend([x(H(b[:,E]-t)<.23,0),H(t-W(b))])
 else:T.extend([C]*9)
 T.extend([I*0+Y.mean()*100,I*0+l.mean()*100]);return C,j(T,dtype=S).T
def Y(H,I):
 F=B.clip(X(27*B.log1p(H.clip(0)*15)),0,255).astype(O);C=I;D=U((A(C),A(F)),dtype=O)
 for G in(6,4,2,0):D=2*D+(F[:,C[:,G]].T>C[:,G+1,E])
 return C[:,8:].view('b')[K(A(C))[:,E],D].sum(0)
def q(I,e,Q):
 p=[o(I,e[0],Q,0),o(I.T,e[1],Q,1)]
 for(q,(D,Y))in f(p):
  A0,A2=p[1-q];T=N[0,A0[A2[:,44]>0]];A3=N[0,D];O=A1(I,N[A3,A(I)-1],N[T,A(I.T)-1])/Q**2;U=O>.1;X,r=U[:-1],U[1:];Z=(X&r).sum(1);R=U.sum(1);F=[Z,Z/(1+(X|r).sum(1)),O[:-1,0],O[1:,0],O[:-1,-1],O[1:,-1],R[:-1],R[1:],R[:-1]/A(T),R[1:]/A(T),0*D+U.mean(),0*D+U[:,0].mean(),0*D+A(T),0*D+W(R),0*D+O[:,0].mean()];g=A(I)-1;s=G(G(I[:,N[T,A(I.T)-1]],1,1),1,0)>0;t=K(g)[:,E];a=(D[:,E]-1-V.accumulate(J(s,t,-g))[D-1])/Q;b=(L.accumulate(J(s,t,2*g)[::-1])[::-1][D]-D[:,E])/Q;h=a+b
  for A4 in(.22,.5,.85,1.2,2.2,4.):F.append((h<A4).sum(1)/(Z+1))
  for C in(a,b,h):F.extend([B.min(C,1),A5(C,1)[:,P(1,A(T)-1)],x(C.clip(0,3),1),C[:,0],C[:,-1]])
  if A(D):
   u=H(D[:,E]-D)
   for C in(Z,Y[:,23],R[1:]):F.extend([B.max(J((u>0)&(u<Q*3.5),C,0),1),x(H(C[:,E]-C)<.24,1)])
  else:F.extend([D]*6)
  c=e[1-q].sum(0).astype(S)[:,E];i=c[D,0];F.extend([i,D*0+c.mean(),D*0+c.max()])
  for A6 in(.38,2.5):X=v(c,D,M(A6*Q)*2+1);j,k=X.min(1).ravel(),X.max(1).ravel();F.extend([j,k,k-j,k-i,i-j])
  for C in(O.max(1),O.sum(1)/(R+.2),O[:,0]/(.02+O.sum(1))):w,y=C[:-1],C[1:];F.extend([w,y,L(w,y)])
  for C in(a,b):l=C-C.min(1)[:,E]<.26;F.extend([l.sum(1),l.mean(1),l.sum(1)/((C<8).sum(1)+.01)])
  m,n=Y[:,16],Y[:,17];z=N[m,n[-1:]]
  for C in[m,n,m+n]:F.extend([B.sum(H(z[:,E]-C)<.42,0),H(C-W(z))if A(C)else C])
  d=h<.36;F.extend([d[:,0],d[:,-1],(d[:,1:]&d[:,:-1]).sum(1),(a<.22).sum(1),(b<.22).sum(1)]);yield(D,AP((Y,*F)).astype(S));I=I.T
def r(AQ,Ac,O,k,P,l,Ad):
 c=A(AQ)-1;W,x=A(O)-1,A(k)-1;y=G(G(AQ[:,k],1,1),1,0)
 def z(A,B=u):return B.reduceat(A,O[:-1],0)
 def m(A):return B.vstack((U((1,x)),A6(A,0)))
 def A7(A,B):return v(A,B,R(3,P//2)).max(1)
 X=z(y)/P**2;I=X>.07;AR=K(c)[:,E];A8=z(J(y>0,AR,c),L);A9=z(J(y>0,AR,-1),V)+1;n=L.accumulate(J(I,A8,2*c)[::-1],axis=0)[::-1];g=V.accumulate(J(I,A9,-c),axis=0);AS=G(k);T=A7(u.reduceat(Ac,k[:-1],1),O[1:-1])/AS;AT=T.mean(1);o=(n[1:]-g[:-1])/P;Ae=A7(y,O[1:-1])/P;C,F=B.triu_indices(W+1,2);AA=m(I);p=m(T>.7);AU=m((o>1.25)&I[:-1]&I[1:]);AV=F-C<=35;C,F=C[AV],F[AV];Y=AA[F]-AA[C];AB,D=J(((p[F-1]==p[C])|((F-C)[:,E]<=3))&((Y<=3)|(AU[F-1]==AU[C])|l&(Y<6))&((Y>0)|((F-C)[:,E]<=3)));C,F=C[AB],F[AB];M=F-C;h=Y[AB,D];Z=(O[F]-O[C])/P;d=(n[C,D]-O[C])/P;e=(O[F]-g[F-1,D])/P;Q=[l+0*C,C,D,F,W-F,x-D,C/W,D/x,M,M/W,0*C+W,0*C+x,Z,AS[D]/P,d,e,H(d-e),H(d-e)/Z,L(d,e),h,h/M,AA[-1,D]/W,X[C,D],X[F-1,D]]
 def a(B):A=m(B);return A[F,D]-A[C,D]
 def AC(B):A=m(B);return A[F-1,D]-A[C,D]
 def AW(B):A=b(B,((1,1),(0,0)));Q.extend([A[C,D],A[F,D],L(A[C,D],A[F,D])])
 AD=a(X);Q.append(a(X**2)/(AD**2+.001))
 for AE in(T,o):AW(AE)
 for AE in(T,Ae,o<.5,o>2,o.clip(0,4)):Q.append(AC(AE)/(M-1))
 AX=B.broadcast_to(AT[:,E],T.shape);AW(AX);Q.extend([AC(AX-T)/(M-1)+1,T.max(0,initial=0)[D],T.sum(0)[D],T.sum(1)[C],T.sum(1)[F-2],AC(T)]);AF=A7(Ad,k[1:-1]).T;AF=AP((U(c),AF,U(c)));AG=z(AF)/G(O)[:,E]
 for AH in(AG[:,:-1],AG[:,1:]):Q.extend([a(AH)/M,AH[C,D],AH[F-1,D]])
 AI=I.sum(1);AJ=J(I,(A9+A8-O[:-1,E]-O[1:,E])/P,0);f=I.sum(0);AY=b(I,((1,1),(0,0)));Q.extend([(Z-d-e).clip(0),AY[C,D],AY[F+1,D]]);Af=(O[:-1]+O[1:])/2;AK=(n[C,D]+g[F-1,D])/2;Ag=AJ.sum(1)[:,E]-AJ;A0=Ag/(AI[:,E]-I+.01)*P/2+Af[:,E];q=H(AK-A0[C,D])/P;r=H(AK-A0[F-1,D])/P;Q.extend([q,r,L(q,r),H(q-r),L(q,r)/Z,C*0+I.mean(),C*0+X.mean(),f[D]/(f.max()+.1),Z/M,d/(1+Z/M),e/(1+Z/M),C*0+P])
 for(A1,A2,Ah)in[(A8-O[:-1,E],C,d),(O[1:,E]-A9,F-1,e)]:A1=A1/P;AL=A5(J(I,A1,c),1)[K(W),V(0,AI-1)//2];s=(H(A1-AL[:,E])<.35)&I;Q.extend([AL[A2],H(Ah-AL[A2]),s.mean(1)[A2],s.mean(0)[D],a(s)/M,(s.sum(1)/(AI+.1))[A2],C*0+s.sum()/(I.sum()+.1)])
 AM=(f==1)&I[0];A3=N[False,I[0],False];AZ=~A3[:-2]&~A3[2:];Q.extend([A3[D],A3[D+2],AM[D],0*C+AM.mean(),0*C+(AM&AZ).sum(),AZ[D]]);i=AG.mean(0);Q.extend([i[D],i[D+1],V.accumulate(i)[D],D<i.argmax(),i.mean()+0*C]);p=i[1:-1]if l else AT;t=N[p>.55,w].argmax()+1;n,g=(D,D+1)if l else(C,F);A4=(I.T if l else I)[:t];Q.extend([C*0+t,g<=t,n<t,g==t,C*0+B.sum(p>.55),C*0+A4.mean(),C*0+A4.size-A4.sum(),C*0+(A4.sum(0)==0).sum(),f[D]+M-h,f[D]-h,W-f[D]+C*0,W-f[D]-M+h]);AN=H(2*AK-A0[C,D]-A0[F-1,D])/P;Q.extend([AN,AN/Z,L(q,r)/(AN+.25)]);Aa=b(I,((0,0),(1,1)))
 for Ab in(Aa[:,:-2],Aa[:,2:]):Y=a(Ab);Q.extend([Y,Y/M,Y-h+M,a(Ab&I)])
 AO=(H(AJ)<.42)&I;Q.extend([a(AO),AO.mean(1)[C],AO.mean(1)[F-1],AD/(M+.01),AD/(X.mean()+.01),a(X.mean(1)[:,E]+X*0)/M]);return C,F,D,j(Q,dtype=S).T
def s(A):
 if P(A.shape)<4:return A
 D=G(A[::4].astype('h'));E=G(D);I=W(H(E))
 if I>8:F=T(A,1);return J(H(A-F)>29,A,F).astype(O)
 B=E.std()/(D.std()+.001)
 if 0<B<1.29:C=A.astype(S);K=C+(2 if B>1.18 else P(14,7/B**2))*(C-T(C,1));return K.clip(0,255).astype(O)
 return A
def t(C):
 I=[];L=[list(q(A,B,C))for(A,B,C)in C];M=C[0][0].shape
 for B in range(2):
  D,O=L[0][B];U=C[0][2];P=1+2*B;Q=Y(O,i)*(4/3)+P;Q-=3*B*(O[:,44]==0);F=[]
  for(V,(W,X,X))in d(L[1:],C[1:]):
   S,Z=V[B]
   if A(S)and A(D):a=Y(Z,i)*(4/3)+P;G=H(S[:,E]*M[B]/W.shape[B]-D);T=G.argmin(0);b=(G.min(0)<U)&(G.argmin(1)[T]==K(A(D)));F.append(J(b,a[T],-15).clip(-30,30))
  c=Q+sum(F)/R(1,A(F));I.append(N[0,D[c>0],M[B]-1])
 return I
def A2(S,T,V):
 L=[]
 for(C,(N,O))in f(((T,V),(V,T))):
  W,Z=A(N),A(O);a=U((W-1,Z-1))
  for(b,(E,c,k))in f(S):
   E=E.T if C else E;d=X(N*(E.shape[0]-1)/N[-1]).astype(M);e=X(O*(E.shape[1]-1)/O[-1]).astype(M)
   if P(G(d).min(),G(e).min())==0:continue
   H,I,J,D=r(E,c[C],d,e,k,C,c[1-C]);h=(H*W+I)*Z+J;F=Y(D,A8)*1.6-(7 if C else 9)
   if C and not b:F+=12*((D[:,72]>.81)&(D[:,79]<.75)&(D[:,92]>0)&(D[:,91]<=3)&(D[:,19]<=1))
   if not b:F+=18*C*(D[:,96]<.5)-18*C*(D[:,72]<.4);l=H,I,J;m=F;i=U(A(F));n=h
   else:q,o,p=B.intersect1d(n,h,return_indices=w,assume_unique=w);i[o]+=F[p].clip(-40,40)
  j=m+i/R(A(S)-1,1);H,I,J=l
  for K in A0(-j):
   if j[K]<0:break
   Q=a[H[K]:I[K],J[K]]
   if not Q.any():Q[:]=1;Q[-1]=-1
  L.append(a[:-1])
 return g(L[0],L[1].T)
def A3(i,L):
 (S,T,Y,Q,s),s=a(~c(~i,M(L*.54)*2+1));S,T,Y,Q=j([S,T,Y,Q])[:,Q>.41*L];V=[]
 for(Z,o)in((T+Q//2,A(i)),(S+Y//2,A(i.T))):
  if not A(Z):return
  b=z(h(Z,minlength=o),B.exp(-.5*(K(-L,L+1)/(.26*L))**2),'same');F=e((b>0)&(b==v(b,K(A(b)),M(L*1.6)).max(1)));F=F[G(N[-L,F])>L*.5];t=R(2,.28*A(V[0][2])-.28)if V else 2;f=F[(H(F[:,E]-Z)<L*.52).sum(1)>=t]
  if A(f)<3:return
  if V:
   F=f
   if P(G(F))<3*L:return
  else:p=H(F[:,E]-f).min(1);F=F[(p==0)|(p>.65*W(G(f)))]
  q=X(2*B.interp(Z,F,K(A(F)))).astype(M);k=q//2;I=q%2
  if H(2*Z-F[k]-F[k+I]).mean()>(.19 if V else .31)*L:return
  V.append((k,I+1,N[0,(F[:-1]+F[1:])//2,o]))
 (u,Q,T),(r,Y,S)=V;l,g=A(T)-1,A(S)-1;O=U((l,g));m=list(d(u,r,Q,Y))
 if A(m)<.55*g*l:return
 for(D,C,I,J)in m:O[D:D+I,C:C+J]+=1
 if O.max()>1:return
 n=[]
 for(D,C,I,J)in m:
  if not D:
   while C and C+J<g and not(O[D:D+I,C-1]+O[D:D+I,C+J]).any():C-=1;J+=2
   if J>1 and C and C+J==g and not O[D:D+I,C-1].any():C-=1;J+=1
  if not C and J==1 and(Q[r==C]>1).any():
   while D and D+I<l and not O[D-1,C]+O[D+I,C]:D-=1;I+=2
  O[D:D+I,C:C+J]=1
  if I*J>1:n.append((D,C,I,J))
 if A(n)>1:return T,S,n
def predict(A,I=E):
 A=l(s(A));F=[]
 for G in(1,.76,1.3):
  B,H,J,C=m(A if G==1 else Z(A,G));K=[n(A,C)for A in(H,H.T)];L=k(J)
  if G==1:
   if I:I(H)
   M=p(K,C,L)
   if M:(D,E),(P,Q)=M;return B,D,E,g(P,Q.T)
   N=A3(J,C)
   if N:return B,*N
   O=B
  if B==O:F.append((L,K,C))
 D,E=t(F);return O,D,E,A2(F,D,E)
from base64 import b85decode as A4
from lzma import decompress as A7
C=B.frombuffer(A7(A4(b'002M$0RR90|NsC0{{R4h+@DARLo%40FadjcNyoc$!<e;o`I2u}TwSBR@9`lGCUcuCW<0d&*LG{l0QBAz&WL+z;&kvyQ_4uLKh-PurWAFJXiVkkKm@0a0su`<i{=DF0acZqay2}=Q6Px^80IV6s9!i>!5_WkMU}a)ddGKmvjL|`b+0nE0$RN@!iztYX90Z$+U#6PhIO*&QiiSN0oh@+4Q(LF0z`b?Hf{k$sV)Nue9@`s5iYtvzgt*Ne}=+hy*xT+x!zhF$nx_U2*nEF+woo&{Fj@#VQT6*o(Zxc_#2eE`n9Z8_%;c4QdDD@5&IS*)vY%C(|f9!W^QlQW0kP&^nemqQCOhYOs$#>HOV9mEbMWCe4v8WRF*ygHU>3&x5LK?LMzIRzr|MCWZ#OeK%(jlKb)gPftio51~O5wU~!^VT8^h>D#aXQxK^l0T4N6-9wRxI1?>eo=5HD)r59z0Tu77))Hdk+%ZoFt$nYVNcPlfbAb;NzBU&^CViz`6uk?x~ZYYiskQ&J;G6ekHoOV{3LOg@oz^5e<_c}U@h5x~7o|J)a`DXR+x*9GC447$SC!wm;Zbkf!__lAXtJi=MYk+c&Igga7h6xtwaH9pk1N2n5f%jKET`6d8A~jG}A;LtiS8eRSCGP29S0i=>Q>DvO7XAyhs?eS*C#Gnd4EGEDt^YPK;I>&J7;bi-M&j}2WU(y-jvjSN)U+vJ`|wWOEu{MDw^PZ${I3}C*CpYCZ`?l8IhPk2*w$rV(ir_jzPdF6!UC&l!c?~~LP!Hbt1R7?hWvHRfGXHO77VB{i@C+Tp;w%jpA>==kHuj(z-;8kvHsG#O}#UGpLUa6p*|$4s+j2XzOu(gSweR84?^TG@uU(M%`uNnB^bEm;MY~)UC!>I9(w+@A`Z-78x^t_x&ToLC1mIKLs$HYw01t>zmMNv8;%W6Z=Xd`77C^NkorwDc!K4wb2~2r@Fh7)z4vR|{8BC^pCT)`{}j72m9XW|TnM7|fY2JvaZfb@cyXP>)nSd##lvGSwyL4j89@ErwEQK$(?j}Lz+xt@YiGyJ<&*|k1TcOmpw{}sB?XSgvFSXa=V9+*RbBo>JaJz{t8hbOhOr)8gKDmG!TnLxSO3*^M&y->2^7gF0~vH~hYq<7OatFN{rW<q=NLTF*MRI`kAzn4y0iMq=(4*F^@vz0R;`5tcz`ooy^FUD(He7=IA8~w98+a{PG1c3M}N(wFH$Um8b-HTg`<W6$i=Om21Y!rX&OrL6mM3(x<J1(>*dZ?{&l!cvm}w(V!t2TC7QPDBg6a0s#?$&TMo+wvXyn<DDi>Iofg<aAG$3Fxn*#VYVK@EW+nbwGs!TB`+GEN@M<Lx4!0CJS`BtW(VIBvDP>P&4htkPfvB&GEO1%)Zqcp<-=#pnN9!K1%l!x_)VUZPv>-F+#UU_q*V0O54u#~ZQk`LbkIaDOpPYhughKm-At^edUS<zqk%5=Cx^jzi#h!e)w2!{#J@tUm&o6tp@$qolFhJky^j;-qVzEoms$~UuR)yC^d{6r<xJRPg_dYcNJ!p%RHUXO&eHl`GV`PcYw@yphzdjv{pv{rbkRdE1p_hWV`8GhAuRPlcyyX#`C<+k!HCCr-DX*Te=*Z7B2OSk01@TE|_;j`=Rw_QNW|yJ2w@?-8WZJxJCKlv=QuUnXln}msaa*2}`UD)=r?Rwa2A8`dBvNl${Er<i`_PqY6X0s$7?8gO%n2!1BxkLEuY8U4`20R{fI$;MAG~PwiNf8mXNbn9V>QD{|5G3SfErIMNlc@z+OO%8T`Ix&SxC<8Nkw8P%#m$IRT3L~8b#@#Rkd0PVUo(lm#k99i&lYH5ZEc4b>OGm`%_1YVQHm<r=Kh&nvSIyB!(Y>Wt%GzD$SEJCfS+ZMbs2Cc1W9|9l-7zpWd~h1paFMNkqaMsoo~cUBa!^u`rOyidG2MiJX}8)9?-1{CwZwBx$3MG#D*_=&u+~$eATjKyxJGOGLgm0?h4$t|M6W(HVi_@(TU<FX*HAY&cV|{7q&$mE{0>D8y@n1uNPqJ<|U(?DpM<te1SK`oBEQ(SWKPSKM6xg9zJ<js-I6JhqgsyiPbSrX?X_eR}+|0yuCMd^#SA$BdHxIO?xV$n27Ji}3!ahEN{n^WP1;yLa}&_+^{vBoLp(M9&$@eA*s&ORlJQzR$Q;z#IX)m7H!zx-se;MtdWS$*uL1Gqh#-t7RGInGU(!1VW>&Ns8C3gSCT%IZS`7;73D_tjan40OkI<r4Se(FB<~(%-3xFJ+g|l3{&oaB`JJXrlHt4S#1Waf9JjA_L4!GQxrl!JG%IzDarWt6xOZEx#kRU*e<iLmb)jB4iA62OUrz=agF(E0jSk^kKH89l@qysmQz$m{3i3dBaqT$-eTd1ZV#AC2D~G>3r_Fac}&}t=C^*^FhyAvnp;8xb7eu6-Z#U|)qUrE6Kr!@f<*={@>v>-rj0;YPw0&wXBucFV}ZUHp_UiF=1CxoF<i*%E`V?A$XxYKM#i}(ZokqRDpsPWn<dFlmF_tpLzO8PMFz+o6!Tgdv_vrwdg>SgcUVFb&`xD{qv_4)$}Qx`n1FX?8BhHx+|A(_dwl(yIU2uA^=l{vP?6rp_93BR6+<`UO>Fr7{~9;|KsnUfokDo+!*=y0dF)E~zQ4R==3zz6q^CRjf&3^9wyHGVbV9aiS|2b7fDYIwk@oeYMZQYwRooaUlOpK9`{WO|8Ici*u{YuXpB0Py;O48>W#^BY87rjRhY=I@*w3J+eas&uM6X(Gg)D#ToF=eutgC@5C-rNx5GYNsVxF3m?%6(oonFg>tH@dgGyPSA!UpEI8A5AXThR!=2YZz}HS~C>_e$nsWC~I}<)&~Zv{KA94RsaLjs{PfTTIpuwzCl&4TjF(#*I0oUVy*FNX}GP7`3+e-DgPC^kQOs*7<sIR7iqEk_M0X+%_TH&UY)AX-ZJH$L|N{5izt9_ALIE459*iFiG&r0-W(tmQ0}c@O9n#o%mrAQCJ*HjXLa2xZ%K3z#Qrc)!~-%QP&;L#H3l9;y<c7`<KoNeiecO*LRZ!es&5g8b>gU`iwn#ms0l_E_o+;5UxUz4<81<0_R;62O`BLh^yU2bf51Vg!`C6h}0B1<6GYMIG2(ch+XQZC!T3)xKYY0<fRf&D2%t8HpK|g)|zSX^$8%0Tf_8(QLsZo8Ucsb5vu2UBnuu&l5!hh)@E1#1W1&+yKs7!Mt1X!`S0@3x1|H_#`w^v^6^6<bg(PrdyY-}`&C9G>Vr}JwlW$jg)n`2q}>^UERo|3Xe?Ph22Il;tGBT9(MFKtTRYJ=lJZKHJ8cr%81M@o-1I+XZLLLMnV|~jt9zMU?ty@1_V%Y|`xHWys}?926Y6b2&5qM<jv`I`*mX!6!7%N33JFs5z+5!Z$oZFCU<a}%A=;z=I2j2=(&w`zS?;D3|7bKB?vUh?1iuMPEd+VkCfKQjQb(Tl#Z>jE$oDII#Ih(qD&KHJddL9yhUhRpcoXATbXi_YRuipk9PSN%l;MqhBM9Dl!oTtVOtNJ+U2=nT6JQL|`bPwP{8Aqe>)XFnYx`E3&K8W&uSP?kBp>yAPAq&IjBaX92v~Vh4AC1$KE6G-&2k&*8+p|7JSgiLjPn3j@Nhj;I|r+oDu|2=-7P=7KwL&=+;_ZployLFxyCP~>>rJ55&rdUn7{')),dtype=O).reshape(24,-1).T
i,A8=C[:90],C[90:]
