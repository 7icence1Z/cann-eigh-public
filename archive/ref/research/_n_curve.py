UB = 188416
ubf = UB//4
def padf(n): return ((n+7)//8)*8
def rows(n): return ((n+15)//16)*16
def vpuse(n):
    pad=padf(n); vst=rows(n)
    return 0 if (pad==n and vst==pad) else vst*vst
def s6m(n):
    pad=padf(n)
    if rows(n)!=pad: return 1
    return 8 if pad<=16 else 4
def s6f(n):
    m=s6m(n)
    return 7*m*padf(n) if m>1 else 0
def invit(n): return 3*n*rows(n)+8*padf(n)
def rbm(n):
    pad=padf(n); vst=rows(n)
    base=2*n*pad+8+vpuse(n)+12*pad+s6f(n)+invit(n)+4*vst
    room=(ubf-base-5376-vst)//(4*vst+8)
    m=((n-2+3)//4)*4
    if m>room: m=(room//4)*4
    if m<4: m=4
    return m
def rbf(n): return (4*rbm(n)+1)*rows(n)+rbm(n)*8
def linf(n):
    pad=padf(n); vst=rows(n)
    return (2*n*pad+8+vpuse(n)+12*pad+s6f(n)+4*vst+rbf(n)+invit(n))
def budget(n):
    aLine = 1<=n<=64
    smUb  = False   # kSmallUb && 1<=n<=64 && !aLine  => always false
    n2Ub  = (n>64) and (n<=200) and (padf(n)==n)
    m1 = 8 if (smUb or n2Ub or aLine) else ((6*n*n+10*n+16) if n<=25 else ((12*n*n+24*n+208) if n<=50 else 8))
    aU = 8 if (smUb or n2Ub or aLine) else ((n*n) if n<=50 else n)
    qU = (n*n) if (smUb or n2Ub or aLine) else ((n*n) if n<=50 else n)
    iF = 6*(n+8) if n<=256 else 8
    kBW = min(n,128)
    kcS50 = ((n+7)//8)*8
    if (smUb or n2Ub or aLine): qb=8
    elif n==64: qb=23680
    elif n<=50: qb = n*kcS50*2+kcS50
    else: qb = n*(((kBW+7)//8)*8)
    sz = 12*n if n2Ub else 3*n
    sv = 8 if n<=50 else (((kBW+7)//8)*8)
    secPlane=((n+9)//8)*8
    secWant = 8 if n<128 else (6*secPlane+38*64)
    secBaseB=(aU+qU+n+m1+qb+sz+sv)*4 + iF*4
    secAddB=secWant*4-(4*secPlane+14*64)*4
    secRoomB=UB-secBaseB
    secFits=(n>=128) and (n<=256) and (not n2Ub) and (secBaseB+secWant*4<=UB) and (4*secAddB<=secRoomB)
    sec = secWant if secFits else 8
    sm = linf(n) if aLine else (8 if not n2Ub else 7*padf(n))
    tot=(aU+qU+n+m1+qb+sz+sv+sec+sm)*4+iF*4
    return dict(n=n,aLine=aLine,smUb=smUb,n2Ub=n2Ub,secFits=secFits,secret=sec,total=tot,
                rem=UB-tot,aU=aU,qU=qU,qb=qb,sz=sz,sv=sv,m1=m1,iF=iF,sm=sm,
                gate=(n>256) or (tot>UB))
print("n,aLine,n2Ub,secFits,sm,sec,total,rem,pct,gate")
for n in range(1,513):
    b=budget(n)
    print("%d,%d,%d,%d,%d,%d,%d,%d,%.1f,%d"%(n,b['aLine'],b['n2Ub'],b['secFits'],b['sm'],b['secret'],b['total'],b['rem'],100.0*b['rem']/UB,b['gate']))