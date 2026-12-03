"""Same random draws as AirBench: crop/alternate flip, shuffle, and gather in one pass."""
import ctypes
from pathlib import Path
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _crop(P, I, S, O, STR_N: tl.constexpr, STR_C: tl.constexpr, STR_H: tl.constexpr,
          STR_W: tl.constexpr, FLIP: tl.constexpr, CL: tl.constexpr, BLOCK: tl.constexpr):
    # 3072 elements per image, exact blocks only. Same stored fp16 values, no arithmetic.
    i = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ix = tl.load(I+i).to(tl.int32)
    y0 = tl.load(S+2*ix).to(tl.int32)+2
    x0 = tl.load(S+2*ix+1).to(tl.int32)+2
    if CL:
        c, y, x = j % 3, j // 96, j // 3 % 32
    else:
        c, y, x = j // 1024, j // 32 % 32, j % 32
    if FLIP:
        x = 31-x
    v = tl.load(P + ix*STR_N + c*STR_C + (y0+y)*STR_H + (x0+x)*STR_W)
    tl.store(O + i*3072 + j, v)


def direct(pad, ix, shifts, flip, cl=False):
    out = torch.empty((len(ix), 3, 32, 32), device=pad.device, dtype=pad.dtype,
                      memory_format=torch.channels_last if cl else torch.contiguous_format)
    _crop[(len(ix), 3)](pad, ix, shifts, out, *pad.stride(), flip, cl, 1024)
    return out


_native = None

def native(pad, ix, shifts, flip, cl):
    global _native
    if _native is None:
        _native=ctypes.CDLL(str(Path(__file__).with_name('crop_native.so'))).launch_crop
        _native.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*7+[ctypes.c_void_p];_native.restype=ctypes.c_int
    assert pad.dtype==torch.float16 and ix.dtype==shifts.dtype==torch.long and ix.is_contiguous() and shifts.is_contiguous()
    out=torch.empty((len(ix),3,32,32),device=pad.device,dtype=pad.dtype,memory_format=torch.channels_last if cl else torch.contiguous_format)
    error=_native(pad.data_ptr(),ix.data_ptr(),shifts.data_ptr(),out.data_ptr(),len(ix),*pad.stride(),int(flip),int(cl),torch.cuda.current_stream().cuda_stream)
    if error: raise RuntimeError(f'CUDA crop launch failed: {error}')
    return out


@torch.compile(fullgraph=True)
def indexed(pad, ix, shifts, flip):
    a = torch.arange(32, device=pad.device)
    xy = shifts[ix]+2
    return pad.permute(0,2,3,1)[ix[:,None,None], xy[:,0,None,None]+a[None,:,None],
                                xy[:,1,None,None]+(31-a if flip else a)[None,None,:]].permute(0,3,1,2).contiguous()


def loader_class(base):
    class Loader(base.CifarLoader):
        method = 'stock'
        def __iter__(self):
            if self.method == 'stock':
                yield from super().__iter__()
                return
            assert self.shuffle and self.drop_last and self.aug == {'flip':True,'translate':2}
            if self.epoch == 0:
                im = self.normalize(self.images)
                self.proc_images['pad'] = F.pad(base.batch_flip_lr(im), (2,)*4, 'reflect')
            p = self.proc_images['pad']
            shifts = torch.randint(-2,3,(len(p),2),device=p.device)
            flip = bool(self.epoch % 2)
            self.epoch += 1
            inds = torch.randperm(len(p),device=p.device)
            for j in range(len(self)):
                ix = inds[j*self.batch_size:(j+1)*self.batch_size]
                if self.method == 'compiled':
                    x = indexed(p, ix, shifts, flip)
                elif self.method in ('cuda','cuda_cl'):
                    x = native(p,ix,shifts,flip,self.method=='cuda_cl')
                else:
                    assert self.method in ('triton','triton_cl')
                    x = direct(p,ix,shifts,flip,self.method=='triton_cl')
                yield x,self.labels[ix]
    return Loader
