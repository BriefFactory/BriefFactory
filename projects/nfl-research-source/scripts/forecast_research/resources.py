"""Windows resource admission before heavyweight imports; no production controls.

The existing refresh lock supplies concurrency. Estimates reject unsafe reads;
the kernel job limit is the backstop, never a promise an admitted job completes.
"""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
import os
import sys
import gc
import traceback

MIB=1024**2
DEFAULT_LIMIT=1024*MIB
RESERVE=4096*MIB
ACTIVE=None

class ResourceDeferred(RuntimeError):
    pass

def memory():
    if os.name!='nt':raise ResourceDeferred('Windows memory admission unavailable')
    class Status(c.Structure):
        _fields_=[('length',w.DWORD),('load',w.DWORD)]+[(n,c.c_ulonglong) for n in ('total_phys','available_phys','total_commit','available_commit','total_virtual','available_virtual','extended')]
    class Counters(c.Structure):
        _fields_=[('cb',w.DWORD),('faults',w.DWORD)]+[(n,c.c_size_t) for n in ('peak_working','working','peak_paged','paged','peak_nonpaged','nonpaged','commit','peak_commit','private')]
    kernel=c.WinDLL('kernel32',use_last_error=True);psapi=c.WinDLL('psapi',use_last_error=True)
    kernel.GetCurrentProcess.restype=w.HANDLE
    status=Status();status.length=c.sizeof(status)
    counters=Counters();counters.cb=c.sizeof(counters)
    psapi.GetProcessMemoryInfo.argtypes=[w.HANDLE,c.c_void_p,w.DWORD]
    if not kernel.GlobalMemoryStatusEx(c.byref(status)) or not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),c.byref(counters),counters.cb):
        raise ResourceDeferred('Cannot verify host/process memory: '+str(c.get_last_error()))
    return dict(private=counters.private,peak_private=counters.peak_commit,available=min(status.available_phys,status.available_commit),available_physical=status.available_phys,available_commit=status.available_commit)

def admit(request=0,*,limit=DEFAULT_LIMIT,reserve=RESERVE,sample=None):
    if type(request) is not int or request<0:raise ResourceDeferred('Invalid resource estimate')
    sample=memory() if sample is None else sample
    if any(type(sample.get(k)) is not int or sample[k]<0 for k in ('private','available')):
        raise ResourceDeferred('Unknown memory observation')
    # Leave room for module imports and small diagnostics, not just the read.
    if sample['private']+request+64*MIB>limit or sample['available']<reserve+max(request,64*MIB):
        raise ResourceDeferred('Insufficient memory: private='+str(sample['private'])+' requested='+str(request)+' available='+str(sample['available'])+' limit='+str(limit)+' reserve='+str(reserve))
    return sample

def selected_limit():
    """Legacy small limits, or exactly one explicitly chosen owner ceiling."""
    try:mib=int(os.environ.get('LANE06_MEMORY_LIMIT_MB','1024'))
    except ValueError as exc:raise ResourceDeferred('Invalid memory limit') from exc
    if not (128<=mib<=1024 or mib in (2048,3072)):
        raise ResourceDeferred('Memory limit must be128..1024,2048 or3072 MiB')
    return mib*MIB

def initial_admission(limit):
    """Above default, reserve the full selected job before heavy imports."""
    sample=admit(limit=limit)
    if limit>DEFAULT_LIMIT:
        for field in ('available_physical','available_commit'):
            if type(sample.get(field)) is not int or sample[field]<RESERVE+limit:
                raise ResourceDeferred('Selected profile needs reserve plus full cap: '+field)
    return sample

def checkpoint(request=0):
    if ACTIVE is not None:
        try:return admit(request,limit=ACTIVE)
        except ResourceDeferred as pressure:
            pressure.pressure_record=exception_record(pressure)
            try:recovery=reclaim()
            except Exception as cleanup:
                pressure.cleanup_error=exception_record(cleanup,release=True)
                raise pressure from None
            if recovery.get('cleanup_error'):
                pressure.cleanup_error=recovery['cleanup_error']
                raise pressure from None
            return admit(request,limit=ACTIVE)

def reclaim():
    """Pressure-only best effort: private commit is not Arrow live allocation."""
    before=memory();gc.collect();pool=None;cleanup_error=None
    arrow=sys.modules.get('pyarrow')
    if arrow is not None:
        pool=arrow.default_memory_pool();before['arrow_live']=pool.bytes_allocated()
        # Installed Arrow docs discourage routine use; this is pressure recovery.
        try:pool.release_unused()
        except Exception as exc:cleanup_error=exception_record(exc,release=True)
    after=memory()
    if pool is not None:after['arrow_live']=pool.bytes_allocated()
    result=dict(before=before,after=after)
    if cleanup_error is not None:result['cleanup_error']=cleanup_error
    return result

def memory_failure(result):
    types={'ResourceDeferred','MemoryError','ArrowMemoryError'}
    return result.get('error_type') in types or result.get('pressure_type') in types

def exception_record(exc,*,release=False):
    """Bound diagnostics; detach all causal/cyclic pressure traceback locals."""
    record=dict(getattr(exc,'pressure_record',{}),error_type=type(exc).__name__,error=str(exc)[:512])
    if hasattr(exc,'cleanup_error'):record['cleanup_error']=exc.cleanup_error
    pending=[exc];seen=set();chain=[];diagnostics=[]
    while pending:
        item=pending.pop()
        if id(item) in seen:continue
        seen.add(id(item));chain.append(item)
        name=type(item).__name__
        if memory_failure({'error_type':name}):record.setdefault('pressure_type',name)
        if len(diagnostics)<16:
            trace=[];tb=item.__traceback__
            while tb is not None and len(trace)<16:
                trace.append(dict(file=tb.tb_frame.f_code.co_filename,function=tb.tb_frame.f_code.co_name,line=tb.tb_lineno));tb=tb.tb_next
            diagnostics.append(dict(error_type=name,error=str(item)[:512],trace=trace))
        for related in (item.__cause__,item.__context__):
            if related is not None:pending.append(related)
    if release or memory_failure(record):
        record['error_chain']=diagnostics;record['chain_nodes']=len(chain)
        if diagnostics[0]['trace']:record['error_trace']=diagnostics[0]['trace']
        for item in chain:
            tb=item.__traceback__;item.__traceback__=None
            if tb is not None:traceback.clear_frames(tb)
    # Ordinary failures retain their original traceback for normal diagnostics.
    return record

def install_limit(limit):
    """Apply aggregate job/process private commit limits before importing pandas."""
    class Basic(c.Structure):
        _fields_=[('process_time',c.c_longlong),('job_time',c.c_longlong),('flags',w.DWORD),('min_ws',c.c_size_t),('max_ws',c.c_size_t),('active',w.DWORD),('affinity',c.c_size_t),('priority',w.DWORD),('scheduling',w.DWORD)]
    class IO(c.Structure):
        _fields_=[(n,c.c_ulonglong) for n in ('reads','writes','other','read_bytes','write_bytes','other_bytes')]
    class Extended(c.Structure):
        _fields_=[('basic',Basic),('io',IO),('process_memory',c.c_size_t),('job_memory',c.c_size_t),('peak_process',c.c_size_t),('peak_job',c.c_size_t)]
    kernel=c.WinDLL('kernel32',use_last_error=True)
    kernel.CreateJobObjectW.argtypes=[c.c_void_p,w.LPCWSTR];kernel.CreateJobObjectW.restype=w.HANDLE
    kernel.SetInformationJobObject.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD]
    kernel.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    kernel.GetCurrentProcess.restype=w.HANDLE;kernel.CloseHandle.argtypes=[w.HANDLE]
    handle=kernel.CreateJobObjectW(None,None)
    if not handle:raise ResourceDeferred('CreateJobObject failed: '+str(c.get_last_error()))
    info=Extended();info.basic.flags=0x100|0x200;info.process_memory=limit;info.job_memory=limit
    if not kernel.SetInformationJobObject(handle,9,c.byref(info),c.sizeof(info)) or not kernel.AssignProcessToJobObject(handle,kernel.GetCurrentProcess()):
        error=c.get_last_error();kernel.CloseHandle(handle)
        raise ResourceDeferred('Kernel memory limit unavailable: '+str(error))
    return kernel,handle

@contextmanager
def budget():
    global ACTIVE
    if ACTIVE is not None:raise ResourceDeferred('Nested resource worker refused')
    limit=selected_limit()
    initial_admission(limit)
    kernel,handle=install_limit(limit);ACTIVE=limit
    # Native thread stacks can dominate commit before any data is loaded.
    # This is process-local; no machine environment or model parameters change.
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    try:
        checkpoint()
        yield
    finally:
        ACTIVE=None;kernel.CloseHandle(handle)

def asset_estimate(path,fmt,columns=None):
    """Conservative admission estimate, not a decoded-memory proof."""
    if fmt=='csv':return path.stat().st_size*16
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as reader:
        metadata=reader.metadata;selected=set(columns) if columns is not None else None
        size=0;count=0
        for group in range(metadata.num_row_groups):
            rg=metadata.row_group(group)
            for index in range(rg.num_columns):
                col=rg.column(index)
                if selected is None or col.path_in_schema in selected:
                    size+=col.total_uncompressed_size;count+=col.num_values
    return size*8+count*32
