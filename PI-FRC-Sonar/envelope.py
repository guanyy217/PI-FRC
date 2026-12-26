"""One-pass stack per side. Uses Python on small inputs when no compiled library is present."""
import bisect
import ctypes as ct
from pathlib import Path
import numpy as np
import sys
def positive(a,b):
    if a>=0 and b>=0:return (a+b)*.5
    if a<=0 and b<=0:return 0.
    u=max(a,b)
    return u*u/(2.*abs(a-b))
def python_area(q,d,idx,caps,out):
    assert len(idx)==len(caps)==len(out) and len(q)==len(d)
    assert np.all(np.diff(idx)>0)and 0<=int(idx[0])<=int(idx[-1])<len(q)
    for step in [1,-1]:
        stack=[];heights=[];saved=np.zeros_like(q)
        t=0 if step==1 else len(idx)-1
        for i in range(len(q))if step==1 else range(len(q)-1,-1,-1):
            while heights and heights[-1]>=d[i]:
                heights.pop()
                stack.pop()
            def area(h):
                if not stack or h<=0:return 0.
                pos=bisect.bisect_left(heights,h)
                if not pos:return 0.
                k=stack[pos-1];nxt=k+step
                base=positive(d[k],d[nxt])-positive(d[k]-h,d[nxt]-h)
                return saved[k]+step*((q[nxt]-q[k])*base+(q[i]-q[nxt])*h)
            saved[i]=area(d[i])
            if 0<=t<len(idx) and idx[t]==i:
                out[t]+=area(min(d[i],caps[t]))
                t+=step
            stack.append(i)
            heights.append(d[i])
if sys.platform=='win32':ext='dll'
elif sys.platform=='darwin':ext='dylib'
else:ext='so'
path=Path(__file__).with_name('area.'+ext)
lib=ct.CDLL(str(path)) if path.is_file() else None
if lib:
    ptr=ct.c_void_p
    lib.calc.argtypes=[ct.c_int,ptr,ptr,ptr,ptr,ct.c_int,ptr]
    lib.calc.restype=None
def evaluate(q,d,idx,caps,out):
    if not lib:
        return python_area(q,d,idx,caps,out)
    assert q.size==d.size and idx.size==caps.size==out.size
    assert all(t.dtype==np.float64 and t.flags.c_contiguous for t in (q,d,caps,out))
    assert idx.dtype==np.int32 and idx.flags.c_contiguous
    lib.calc(len(d),q.ctypes.data,d.ctypes.data,idx.ctypes.data,caps.ctypes.data,len(caps),out.ctypes.data)
