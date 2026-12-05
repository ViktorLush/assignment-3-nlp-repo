"""Pinned public checkpoints; no remote code or externally sent input text."""
import gc
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import snapshot_download

from .data import sha256
from .phase1 import write_json
from .phase3_core import fingerprint, read_json


def device():
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def snapshot(study, key):
    spec=study.manifest['models'][key]
    return snapshot_download(spec['model_id'],revision=spec['revision'],token=False,
        cache_dir=os.environ.get('PHASE3_CHECKPOINT_CACHE',str(study.output/'cache/checkpoints')),
        allow_patterns=['config.json','model.safetensors','pytorch_model.bin','tokenizer.json',
                        'tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt','spm.model'])


def last_token_pool(hidden, mask):
    """Official Qwen last-nonpadding-token pooling for either padding side."""
    if bool((mask[:,-1].sum()==mask.shape[0]).item()):
        return hidden[:,-1]
    positions=mask.shape[1]-1-torch.flip(mask,[1]).argmax(1)
    return hidden[torch.arange(len(hidden),device=hidden.device),positions]


def release():
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def embed(study,texts,row_ids,tag):
    if tag!='fit799' and not (study.output/'model_selection.json').exists():
        raise ValueError('Freeze final selection before holdout/test inference')
    spec=study.manifest['EXP-08']; dev=device()
    key=fingerprint({'texts':list(texts),'row_ids':np.asarray(row_ids).tolist(),
                     'spec':spec,'checkpoint':study.manifest['models']['qwen'],'device':dev})
    path=study.output/f'cache/embeddings/{tag}-{key[:16]}.npz'; meta_path=path.with_suffix('.json')
    if path.exists():
        meta=read_json(meta_path)
        if meta['fingerprint']!=key or meta['sha256']!=sha256(path): raise ValueError('Embedding cache changed')
        with np.load(path) as z:
            if not np.array_equal(z['row_ids'],row_ids): raise ValueError('Cache row alignment')
            return z['embeddings'].copy()
    torch.manual_seed(42); torch.set_num_threads(4)
    tick=time.perf_counter(); local=snapshot(study,'qwen')
    tokenizer=AutoTokenizer.from_pretrained(local,padding_side='left',trust_remote_code=False,local_files_only=True)
    model=AutoModel.from_pretrained(local,dtype=torch.float32,trust_remote_code=False,local_files_only=True,attn_implementation='sdpa').to(dev).eval()
    model.requires_grad_(False)
    load_seconds=time.perf_counter()-tick
    lengths=[len(x) for x in tokenizer(list(texts),truncation=False)['input_ids']]
    if max(lengths)>spec['max_length']:
        raise ValueError('Registered length truncates fitting text; stop and document before changing protocol')
    chunks=[];start=time.perf_counter()
    with torch.inference_mode():
        for offset in range(0,len(texts),spec['batch_size']):
            batch=list(texts[offset:offset+spec['batch_size']])
            enc=tokenizer(batch,padding=True,truncation=True,max_length=spec['max_length'],return_tensors='pt').to(dev)
            hidden=model(**enc).last_hidden_state
            pooled=last_token_pool(hidden,enc['attention_mask'])
            chunks.append(torch.nn.functional.normalize(pooled,p=2,dim=1).cpu().numpy())
            if offset%128==0: print('Qwen encoding',offset,'/',len(texts),flush=True)
    embeddings=np.concatenate(chunks).astype(np.float32)
    if embeddings.shape!=(len(texts),1024) or not np.isfinite(embeddings).all() or not np.allclose(np.linalg.norm(embeddings,axis=1),1.,atol=1e-5):
        raise ValueError('Invalid Qwen embeddings')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,row_ids=row_ids,embeddings=embeddings)
    write_json(meta_path,{'fingerprint':key,'sha256':sha256(path),'checkpoint':study.manifest['models']['qwen'],
        'spec':spec,'device':dev,'encoding_seconds':time.perf_counter()-start,'load_seconds':load_seconds,
        'parameter_count':sum(p.numel() for p in model.parameters()),'trainable_parameters':0,
        'max_tokens':max(lengths),'p50_tokens':float(np.median(lengths)),'truncated_rows':0,'embedding_bytes':embeddings.nbytes,
        'driver_allocated_bytes_after_encoding':torch.mps.driver_allocated_memory() if dev=='mps' else None})
    del model;release()
    return embeddings
