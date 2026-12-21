"""Load specializations compiled in the current queue job."""
import torch
from pathlib import Path
import ctypes as ct,hashlib,subprocess,os
from model import stream,arg

def build(name):
    src=Path(__file__).with_name(name+'.cu')
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    out=Path(os.environ['WORK'])/'build'/(name+'_'+key+'.so')
    if not out.is_file():
        nvcc=Path(os.environ['CUDA_HOME'])/'bin/nvcc'
        subprocess.check_call([str(nvcc),'-std=c++17','-arch=sm_89','-Xcompiler','-fPIC',
                              '--cudart','shared','-shared','-O3',str(src),'-o',str(out)])
    return ct.CDLL(str(out))
lib=build('vision')
def norm(x,layer,skip=None):
    y=torch.empty_like(x)
    r=torch.empty_like(x) if skip is not None else x
    lib.resnorm(stream(),arg(x),arg(skip),arg(layer.weight),arg(layer.bias),arg(r),arg(y))
    return r,y
