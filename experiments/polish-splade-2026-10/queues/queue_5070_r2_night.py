"""C0 + R1-gt -> exact top60 -> teacher verification -> authorized R2; no cleanup."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, save_json, digest, now
import queue_5070_followup as f
import queue_5070_c0_r2 as controls
from queue_5070_rq import measured
from reranker_night_policy import normalization_choice
from reranker_candidate_policy import validate_candidate_proof

STATE = ROOT / 'logs/reranker-r2-night-20261114-state.json'
PRIORITY = ROOT / 'logs/release-benchmarks-priority-20261114.json'


def status(value, **extra):
    save_json(STATE, dict(status=value, time=now(), pid=os.getpid(), **extra))


def stopped():
    return json.loads(PRIORITY.read_text()).get('user_stop', False)


def main():
    import fcntl
    import yaml
    os.chdir(ROOT)
    with (ROOT / 'logs/reranker-r2-night.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if stopped():
                status('stopped_by_user'); return
            result = json.loads(controls.RESULT.read_text())
            if all(k in result for k in ['C0', 'R1-gt']): break
            status('waiting_C0_and_R1gt', completed=[k for k in ['C0', 'R1-gt'] if k in result])
            time.sleep(20)
        priority=json.loads(PRIORITY.read_text())
        priority.update(allow_benchmarks_in_gap=False,reason='R2 ready; release yields after its current task')
        save_json(PRIORITY,priority)
        assets = json.loads((ROOT / 'logs/r2-assets-20261114-ready.json').read_text())
        reference = json.loads((EXP / 'results/data/rq-results-20261113.json').read_text())
        from queue_5070_query_front import stage2_arm
        choice = normalization_choice(result['C0'], result['R1-gt'], reference['arms']['rr'], stage2_arm('t1-b'))
        choice.update(normalization='global',reason='User explicitly approved global teacher temperatures on 2026-11-15',authorized_by='user decision 2026-11-15')
        save_json(ROOT / 'logs/r2-normalization-choice-20261114.json', dict(choice, time=now()))
        controls.STATE = STATE
        env = dict(os.environ, WANDB_MODE='disabled', ORPHAN_GUARD_EXEMPT='1', PYTHONUNBUFFERED='1',
                   TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONPATH=str(ROOT),
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        javas = list((Path.home() / 'opt').glob('jdk-21*')) + list(Path('/usr/lib/jvm').glob('*21*'))
        if javas:
            env['JAVA_HOME'] = str(javas[0]); env['PATH'] = str(javas[0] / 'bin') + os.pathsep + env['PATH']
        work = ROOT / 'cache/reranker-20261114'; mining = work / 'top60'; scores = work / 'scores'
        # Mining helper has no GPU lock; the scoring helper acquires its own lock.
        if not (mining / 'top60-complete.json').exists():
            with (ROOT / 'logs/gpu_5070.lock').open('a') as gpu:
                fcntl.flock(gpu, fcntl.LOCK_EX)
                if stopped(): status('stopped_by_user'); return
                controls.command([str(PYTHON), str(f.KITCHEN / 'prepare_r2_top60_5070.py'), '--root', str(ROOT),
                    '--rows', assets['mining_rows'], '--miner', assets['miner'], '--output', str(mining)], 'r2-original-top60', env)
        proof = json.loads((mining / 'top60-complete.json').read_text())
        validate_candidate_proof(proof)
        if proof['archive_sha256'] != digest(mining / 'top60-original-miner.jsonl.gz'):
            raise ValueError('Verified candidate archive changed')
        status('approved_top60_ready', matching_rows_percent=proof['matching_rows_percent'], pools=proof['pools'],user_approval=proof.get('user_approval'))
        import gzip
        sys.path.insert(0,str(f.KITCHEN))
        from prepare_r2_top60_5070 import sample_epoch
        sampling=[dict(negatives=0,borrowed_other_band=0,outside_window=0) for _ in range(2)]
        with gzip.open(mining / 'top60-original-miner.jsonl.gz','rt',encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                for epoch,stats in enumerate(sampling):
                    chosen,counts=sample_epoch(row,epoch,allow_fallback=True,return_stats=True)
                    stats['negatives']+=len(chosen)
                    for key in counts:stats[key]+=counts[key]
        for stats in sampling:stats['outside_fraction']=stats['outside_window']/stats['negatives']
        save_json(EXP/'results/data/r2-sampling-preflight-20261114.json',dict(epochs=sampling,outside_fraction_gate=.02))
        if any(s['outside_fraction']>.02 for s in sampling):
            status('sampling_exceeds_2percent_requires_user',epochs=sampling)
            raise ValueError('More than 2% outside-window negatives; user decision required before training')
        if stopped(): status('stopped_by_user'); return
        scored = scores / 'top60-all-teachers.jsonl.gz'
        if not Path(str(scored) + '.complete.json').exists():
            controls.command([str(PYTHON), str(f.KITCHEN / 'score_r2_top60_5070.py'), '--root', str(ROOT),
                '--archive', str(mining / 'top60-original-miner.jsonl.gz'), '--soup-v9b', assets['soup_v9b'],
                '--output', str(scores)], 'r2-teacher-scoring', env)
        if json.loads(Path(str(scored)+'.complete.json').read_text())['sha256'] != digest(scored):
            raise ValueError('Scored archive changed')
        data = ROOT / 'datasets/arms/reranker-20261114/R2/R2-two-epoch-blocks.jsonl'
        manifest_path = Path(str(data) + '.manifest.json')
        if not manifest_path.exists():
            controls.command([str(PYTHON), str(f.KITCHEN / 'build_r2_epoch_blocks_5070.py'), '--root', str(ROOT),
                '--scored-top60', str(scored), '--normalization', choice['normalization']], 'r2-epoch-blocks', env)
        data_manifest = json.loads(manifest_path.read_text())
        if data_manifest['normalization'] != choice['normalization'] or data_manifest['output_sha256'] != digest(data):
            raise ValueError('Frozen R2 data changed')
        if any(s['outside_fraction'] > .02 for s in data_manifest['sampling']):
            raise ValueError('Outside-window share exceeds user 2% gate; no training')
        if stopped(): status('stopped_by_user'); return
        config = yaml.safe_load((EXP / 'configs/next/5070/reranker-20261114-r2-PREPARED.yaml').read_text())
        target = EXP / 'configs/next/5070/reranker-20261114-r2.yaml'
        if target.exists() and yaml.safe_load(target.read_text()) != config: raise ValueError('R2 config changed')
        target.write_text(yaml.safe_dump(config, sort_keys=False))
        original = json.loads((ROOT / 'logs/mlm-stage2-20261111-manifest.json').read_text())['specs']['t1-b']
        spec = dict(tag='rq-r2',config=str(target),config_sha256=digest(target),data=str(data),
            start=original['start'],start_sha256=original['start_sha256'],run_name='arm-reranker-20261114-r2',
            epochs=2,batch_size=2,accumulation=16,quarter_measurements=False)
        manifest = json.loads(f.MANIFEST.read_text())
        if 'rq-r2' in manifest['specs'] and manifest['specs']['rq-r2'] != spec: raise ValueError('Frozen R2 inputs changed')
        manifest['specs']['rq-r2'] = spec; save_json(f.MANIFEST, manifest)
        with (ROOT / 'logs/gpu_5070.lock').open('a') as gpu:
            fcntl.flock(gpu, fcntl.LOCK_EX)
            f.bind_measurements(); f.__file__ = str(Path(__file__).with_name('queue_5070_s1_worker.py'))
            f.measurements.run_command = controls.command; f.measurements.evaluate = controls.evaluate
            status('R2_training', normalization=choice, sampling=data_manifest['sampling'])
            trained = f.train('rq-r2', env)
            status('R2_evaluation')
            arm = measured(Path(trained['final']), 'rq-r2', env)
        result = json.loads(controls.RESULT.read_text()); result['R2'] = dict(arm, normalization=choice, sampling=data_manifest['sampling'])
        result['R2_comparison'] = {k+'_delta':arm[k]['score']-stage2_arm('t1-b')[k]['score'] for k in ['tiny10','heldout8']}
        result['R2_comparison']['postings_ratio']=arm['cost']['metrics']['postings_per_query']/stage2_arm('t1-b')['cost']['metrics']['postings_per_query']
        result['R2_comparison']['both_quality_gains_at_least_0_2']=all(result['R2_comparison'][k+'_delta']>=.2 for k in ['tiny10','heldout8'])
        result['R2_comparison']['cost_within_5percent']=abs(result['R2_comparison']['postings_ratio']-1)<=.05
        proof_summary={k:v for k,v in proof.items() if k!='mismatch_rows'}
        proof_summary.update(mismatched_old_sample_rows=len(proof['mismatch_rows']),full_verification=str(mining/'top60-verification.json'))
        result['R2_reproduction']=dict(top60=proof_summary,teacher=json.loads((scores/'current-teacher-reproduction-full.json').read_text()))
        result.update(status='R2_completed_no_additional_training',updated_at=now())
        save_json(controls.RESULT,result); controls.report(result)
        report_path=EXP/'results/summary_5070_C0_R2_20261114.md'
        with report_path.open('a') as out:
            out.write('\n## R2: kontrola i odczyt\n\n'+json.dumps(dict(normalization=choice,sampling=data_manifest['sampling'],comparison=result['R2_comparison'],reproduction=result['R2_reproduction']),ensure_ascii=False,indent=2)+'\n')
            if result['R2_comparison']['both_quality_gains_at_least_0_2']:
                out.write('\nPropozycja do decyzji: replikacja na drugim ziarnie i przeniesienie przepisu na dose3 na 3060; brak dodatkowego treningu. Przed potwierdzeniem uwzględnić stosunek kosztów.\n')
        choice = json.loads(PRIORITY.read_text()); choice.update(allow_benchmarks_in_gap=True,reason='R2 finished; release full then static, reference afterwards')
        save_json(PRIORITY,choice)
        status('R2_completed_release_next', result=str(controls.RESULT))
        subprocess.run(['systemctl','--user','start','splade-release-package.service'],check=True)


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        status('failed_requires_review', error=repr(exc))
        if not stopped():
            priority=json.loads(PRIORITY.read_text())
            priority.update(allow_benchmarks_in_gap=True,reason='R2 needs review; independent release benchmarks fill the gap')
            save_json(PRIORITY,priority)
            subprocess.run(['systemctl','--user','start','splade-release-package.service'],check=True)
        raise
