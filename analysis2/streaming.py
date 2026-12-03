"""Two-pass streaming reduction; preserve original evenly spaced sampling."""
import numpy as np

def reduce_events(events, counts=None):
    events=iter(events); lengths=[]; cursor=0
    def read(event, value, path):
        nonlocal cursor
        if event=='start_map':
            obj={}
            for e,k in events:
                if e=='end_map': return obj
                assert e=='map_key'
                e,v=next(events); obj[k]=read(e,v,path+(k,))
        elif event=='start_array':
            target=(len(path)==6 and path[:2]==('enrichment','datasets') and path[3]=='fields_summary' and path[5]=='values')
            if target:
                n=0; selected=[]
                if counts is not None:
                    length=counts[cursor]; cursor+=1
                    keep=set(range(length)) if length<=50 else set(np.linspace(0,length-1,50,dtype=int))
                for e,v in events:
                    if e=='end_array': break
                    item=read(e,v,path+(None,))
                    if counts is not None and n in keep: selected.append(item)
                    n+=1
                if counts is None: lengths.append(n)
                else: assert n==length
                return selected
            arr=[]
            for e,v in events:
                if e=='end_array': return arr
                arr.append(read(e,v,path+(None,)))
        else:
            assert event in ('string','number','boolean','null'), event
            return value
    e,v=next(events); obj=read(e,v,())
    if counts is not None: assert cursor==len(counts)
    return obj,lengths

def read_sampled(z,filename):
    import ijson
    with z.open(filename) as f:
        _,counts=reduce_events(ijson.basic_parse(f,use_float=True))
    with z.open(filename) as f:
        obj,_=reduce_events(ijson.basic_parse(f,use_float=True),counts)
    return obj
