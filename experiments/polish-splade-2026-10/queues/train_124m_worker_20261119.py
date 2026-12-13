"""Checkpoint-compatible training worker and CUDA step/memory profile."""
import argparse,json,sys,time,subprocess
from pathlib import Path
import torch,yaml
from transformers import TrainerCallback
from sentence_transformers import SparseEncoderTrainer
from queue_5070_p1_train import ROOT,EXP,save_json,digest,now,attach_checkpoint_observer
sys.path.insert(0,str(ROOT))
from training.backends import sentence_transformers_backend as backend
from training.backends.splade_checkpoint_compat import restore_and_verify_mlm_weights,clear_single_device_map,add_decoder_bias_alias,reload_sparse_model_on_cpu
from training.train import main as train_main

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--record',required=True);parser.add_argument('--resume');parser.add_argument('--activation-checkpointing',action='store_true');args=parser.parse_args()
    config=Path(args.config);cfg=yaml.safe_load(config.read_text());start=Path(cfg['architectures'][0]);data=Path(cfg['train_data'])
    result=dict(start=str(start),start_sha256=digest(start/'model.safetensors'),config=str(config),config_sha256=digest(config),data_sha256=digest(data),completed=False,steps=[],started=now())
    if args.activation_checkpointing:
        result['execution_overrides']={'gradient_checkpointing':True}
        original_training_args=backend._training_args
        def training_args(output_dir,backend_config,training_arguments_cls):
            return original_training_args(output_dir,dict(backend_config,gradient_checkpointing=True),training_arguments_cls)
        backend._training_args=training_args
    build_original=backend._build_splade_model
    def build(*a,**kw):
        model=build_original(*a,**kw);clear_single_device_map(model[0].auto_model)
        result['weight_restore']=restore_and_verify_mlm_weights(model,start)
        result['loaded_bias_mean']=float(model[0].auto_model.lm_head.bias.detach().float().mean())
        return model
    backend._build_splade_model=build
    if args.resume:
        result['resume_from_checkpoint']=args.resume
        resume_state=json.loads((Path(args.resume)/'trainer_state.json').read_text())
        result['resume_step']=resume_state['global_step']
        def reload_checkpoint(trainer,path):
            result['resume_weight_restore']=reload_sparse_model_on_cpu(trainer,Path(path))
            print('[INFO] Verified resumed model: '+json.dumps(result['resume_weight_restore']),flush=True)
        SparseEncoderTrainer._load_from_checkpoint=reload_checkpoint
    class Monitor(TrainerCallback):
        def on_train_begin(self,args,state,control,**kw):
            assert args.per_device_train_batch_size==2 and args.gradient_accumulation_steps==16, 'Physical batch recipe changed'
            if 'resume_step' in result:
                assert state.global_step==result['resume_step'], 'Checkpoint progress was not restored'
                assert state.max_steps==resume_state['max_steps'], 'Resumed training schedule changed'
                print(f'[INFO] Resumed step {state.global_step}/{state.max_steps}; gradient_checkpointing={args.gradient_checkpointing}',flush=True)
            torch.cuda.reset_peak_memory_stats();result['output_dir']=args.output_dir
            self.last_report=time.monotonic()
            self.skipped=False;self.consecutive_skips=0
        def on_step_begin(self,args,state,control,**kw):
            if len(result['steps'])<16:self.begin=torch.cuda.Event(enable_timing=True);self.begin.record()
        def on_step_end(self,args,state,control,**kw):
            self.skipped=bool(getattr(kw.get('optimizer'),'step_was_skipped',False))
            self.consecutive_skips=self.consecutive_skips+1 if self.skipped else 0
            if self.consecutive_skips>16:raise RuntimeError('More than 16 consecutive AMP overflows')
            if len(result['steps'])<16:
                end=torch.cuda.Event(enable_timing=True);end.record();torch.cuda.synchronize()
                result['steps'].append(dict(step=state.global_step,gpu_step_ms=self.begin.elapsed_time(end),optimizer_step_skipped=self.skipped,allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved()))
                save_json(Path(args.output_dir)/'cuda-step-profile.json',result)
            if time.monotonic()-self.last_report>=12*3600:
                report=ROOT/'results/long_stage_124m_progress.md'
                report.write_text(f'# Etap 124M — postęp\n\n{now()}: {config.name}, krok {state.global_step}/{state.max_steps}.\n\nFizyczny batch 2, akumulacja 16; harmonogram tej epoki bez zmian.\n')
                subprocess.run(['git','add','--',str(report.relative_to(ROOT))],cwd=ROOT,check=True)
                subprocess.run(['git','commit','-m','Record long-stage 124M training progress','--',str(report.relative_to(ROOT))],cwd=ROOT,check=True)
                self.last_report=time.monotonic()
        def on_log(self,args,state,control,logs=None,**kw):
            if logs:
                import math
                if any(isinstance(v,float) and not math.isfinite(v) for k,v in logs.items() if k=='loss' or (k=='grad_norm' and not self.skipped)):raise RuntimeError('Nonfinite training telemetry')
        def on_save(self,args,state,control,**kw):
            p=Path(args.output_dir)/f'checkpoint-{state.global_step}'
            if (p/'model.safetensors').exists():add_decoder_bias_alias(p)
        def on_train_end(self,args,state,control,**kw):
            result.update(step=state.global_step,max_steps=state.max_steps,completed=state.global_step==state.max_steps,final=str(Path(args.output_dir)/'final'))
    attach_checkpoint_observer(Monitor)
    argv=['--config',str(config)]
    # The output directory is already fixed by this queue. Explicit checkpoint
    # paths inject a redundant backend output_dir into the resolved config and
    # break its immutable fingerprint. Resume latest in that same directory;
    # Monitor verifies the selected checkpoint's exact step and schedule.
    if args.resume:argv+=['--resume']
    else:argv+=['--resume-if-available']
    code=train_main(argv)
    if code:raise RuntimeError('Trainer exit '+str(code))
    assert result['completed']
    final=Path(result['final']);add_decoder_bias_alias(final)
    result.update(final_sha256=digest(final/'model.safetensors'),finished=now());save_json(Path(args.record),result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
