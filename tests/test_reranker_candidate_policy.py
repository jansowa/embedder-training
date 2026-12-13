import copy
import importlib.util
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[1]/'experiments/polish-splade-2026-10/queues/reranker_candidate_policy.py'
spec=importlib.util.spec_from_file_location('candidate_policy',path);policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)


def proof():
    return dict(rows=20292,pools={'default':11627,'squadv2-v2':18569,'karoljez-strict_fast_v1':24409},
                mismatch_rows=[1],archive_sha256='a',baseline_sha256='b',miner_sha256='c',input_sha256='d')


def test_mismatch_needs_approval_bound_to_exact_artifacts():
    p=proof()
    with pytest.raises(ValueError,match='explicit user approval'):policy.validate_candidate_proof(p)
    p['user_approval']=dict(decision='accepted_reconstructed_5070_candidates',**{k:v for k,v in p.items() if k.endswith('_sha256')})
    policy.validate_candidate_proof(p)
    p['archive_sha256']='different'
    with pytest.raises(ValueError,match='bound'):policy.validate_candidate_proof(p)


def test_approval_does_not_accept_a_different_pool():
    p=proof();p['mismatch_rows']=[];policy.validate_candidate_proof(p)
    p['pools']['default']+=1
    with pytest.raises(ValueError,match='pools'):policy.validate_candidate_proof(p)
