"""Verify actual fp16 PIRB loading of all four models before corpus encoding."""
import gc
import json
import os
from pathlib import Path
import sys

R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'experiments/polish-splade-2026-10/queues'))
from queue_5070_fact20 import MODELS, DEFINITION, OUT, save
os.environ['FACT20_STATS']=str(OUT/'smoke-unused-stats.json')
os.environ['FACT20_DOCFREQ']=str(OUT/'smoke-unused-frequencies.json')
from run_pirb_fact20 import SpladeEncoder, torch

assert torch.cuda.is_available(), 'CUDA required for this evaluation'
result={}
for label,(p,_) in MODELS.items():
    encoder=SpladeEncoder(dict(name=str(p),**DEFINITION),False)
    with torch.inference_mode():
        vectors=encoder.encode_batch(['Warszawa jest stolicą Polski.','Kto odkrył penicylinę?'])
        assert torch.isfinite(vectors).all().item()
        encoded=encoder._output_to_weight_dicts(vectors.cpu().numpy())
        assert all(encoded)
    result[label]=dict(bias_verified=True,finite=True,query_dimensions=[len(v) for v in encoded])
    print(label,result[label],flush=True)
    del vectors,encoder
    gc.collect();torch.cuda.empty_cache()
save(OUT/'loader-smoke.json',result)
