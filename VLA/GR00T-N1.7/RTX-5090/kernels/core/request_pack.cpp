#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
__attribute__((target("avx512f"))) static void copy_image(void* dst, const void* src, size_t size){
 auto* out=(char*)dst;auto* in=(const char*)src;
 for(size_t i=0;i<size;i+=256){
    __m512i v0=_mm512_loadu_si512(in+i),v1=_mm512_loadu_si512(in+i+64),v2=_mm512_loadu_si512(in+i+128),v3=_mm512_loadu_si512(in+i+192);
    _mm512_stream_si512((__m512i*)(out+i),v0);_mm512_stream_si512((__m512i*)(out+i+64),v1);
    _mm512_stream_si512((__m512i*)(out+i+128),v2);_mm512_stream_si512((__m512i*)(out+i+192),v3);
 }
 _mm_sfence();
}
#endif
// Copy real fields on every call. PyBuffer_ToContiguous preserves strided array support.
extern "C" int request_io(uint64_t,uint64_t,void*,const void*,size_t,void*,const void*,size_t);
static PyObject *pack(PyObject *,PyObject *args){
    PyObject *obs,*fields,*dest;
    unsigned long long handle, stream, gpu_in, cpu_in, input_bytes, cpu_out, gpu_out, output_bytes, noise;
    if(!PyArg_ParseTuple(args,"OO!OKKKKKKKKK",&obs,&PyTuple_Type,&fields,&dest,&noise,&handle,&stream,&gpu_in,&cpu_in,&input_bytes,&cpu_out,&gpu_out,&output_bytes)) return nullptr;
    int error=0;
    Py_buffer dst;
    if(PyObject_GetBuffer(dest,&dst,PyBUF_WRITABLE)) return nullptr;
    Py_ssize_t offset=0;
    for(Py_ssize_t i=0; i<PyTuple_GET_SIZE(fields); ++i){
        PyObject *f=PyTuple_GET_ITEM(fields,i),*key;
        Py_ssize_t dim;
        if(!PyArg_ParseTuple(f,"On",&key,&dim)) goto fail;
        PyObject *item=PyObject_GetItem(obs,key);
        if(!item) goto fail;
        Py_buffer b;
        int status=PyObject_GetBuffer(item,&b,PyBUF_FORMAT|PyBUF_STRIDES);
        Py_DECREF(item);
        if(status) goto fail;
        const bool image=dim==0;
        bool ok=image ? b.ndim==5 && b.shape[2]==256 && b.shape[3]==256 && b.shape[4]==3 && b.itemsize==1 && !strcmp(b.format,"B")
                      : b.ndim==3 && b.shape[2]==dim && b.itemsize==4 && (!strcmp(b.format,"f")||!strcmp(b.format,"<f")||!strcmp(b.format,"=f"));
        if(!ok || b.shape[0]!=1 || b.shape[1]!=1 || b.len>dst.len-offset){
            PyErr_SetString(PyExc_ValueError,"invalid LIBERO input layout");
            PyBuffer_Release(&b);goto fail;
        }
        char *p=(char*)dst.buf+offset;
        if(PyBuffer_IsContiguous(&b,'C')){
#if defined(__x86_64__)
            if(image && !(uintptr_t(p)&63) && !(b.len&255) && __builtin_cpu_supports("avx512f"))copy_image(p,b.buf,b.len);
            else
#endif
            memcpy(p,b.buf,b.len);
        }
        else status=PyBuffer_ToContiguous(p,&b,b.len,'C');
        offset+=b.len;
        PyBuffer_Release(&b);
        if(status) goto fail;
    }
    if(offset!=dst.len){PyErr_SetString(PyExc_ValueError,"unexpected input size");goto fail;}
    PyBuffer_Release(&dst);
    if(offset+40*132*2!=input_bytes){
        PyErr_SetString(PyExc_ValueError,"invalid request layout");return nullptr;
    }
    memcpy((char*)cpu_in+offset,(const void*)noise,40*132*2);
    Py_BEGIN_ALLOW_THREADS
    error=request_io(handle,stream,(void*)gpu_in,(void*)cpu_in,input_bytes,(void*)cpu_out,(void*)gpu_out,output_bytes);
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(error);
fail:
    PyBuffer_Release(&dst);
    return nullptr;
}
static PyMethodDef methods[]={{"pack",pack,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
static PyModuleDef mod={PyModuleDef_HEAD_INIT,"request_pack",nullptr,-1,methods};
PyMODINIT_FUNC PyInit_request_pack(){return PyModule_Create(&mod);}
