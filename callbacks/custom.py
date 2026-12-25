import json
import os
import shutil
import time
from pathlib import Path

import torch
from omegaconf import DictConfig
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.callbacks import ModelCheckpoint

from callbacks.detection import DetectionVizCallback


def get_ckpt_callback(config: DictConfig) -> ModelCheckpoint:
    model_name = config.model.name

    prefix = 'val'
    if model_name == 'rnndet':
        metric = 'AP'
        mode = 'max'
    else:
        raise NotImplementedError
    ckpt_callback_monitor = prefix + '/' + metric
    filename_monitor_str = prefix + '_' + metric

    ckpt_filename = 'epoch={epoch:03d}-step={step}-' + filename_monitor_str + '={' + ckpt_callback_monitor + ':.2f}'
    cktp_callback = ModelCheckpoint(
        monitor=ckpt_callback_monitor,
        filename=ckpt_filename,
        auto_insert_metric_name=False,  # because backslash would create a directory
        save_top_k=1,
        mode=mode,
        every_n_epochs=config.logging.ckpt_every_n_epochs,
        save_last=True,
        verbose=True)
    cktp_callback.CHECKPOINT_NAME_LAST = 'last_epoch={epoch:03d}-step={step}'
    return cktp_callback


def get_viz_callback(config: DictConfig) -> Callback:
    model_name = config.model.name

    if model_name == 'rnndet':
        return DetectionVizCallback(config=config)
    raise NotImplementedError


class DrivePeriodicSyncCallback(Callback):
    def __init__(self):
        super().__init__()
        sync_dir = os.environ.get('SMAMBA_DRIVE_SYNC_DIR', '').strip()
        self.sync_dir = Path(sync_dir) if sync_dir else None
        self.save_every = max(1, int(os.environ.get('SMAMBA_SAVE_EVERY_STEPS', '1000')))
        self.log_every = max(1, int(os.environ.get('SMAMBA_LOG_EVERY_STEPS', '100')))
        self._t0 = None
        self._start_step = 0
        self._last_logged_step = -1
        self._last_saved_step = -1
        self._best_ap = None
        if self.sync_dir is not None:
            self.sync_dir.mkdir(parents=True, exist_ok=True)
            meta_file = self.sync_dir / 'latest_step.json'
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding='utf-8'))
                    if meta.get('best_ap') is not None:
                        self._best_ap = float(meta['best_ap'])
                except Exception:
                    pass

    def _append_log(self, msg: str):
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{ts}] {msg}'
        print(line, flush=True)
        if self.sync_dir is not None:
            try:
                with open(self.sync_dir / 'progress.log', 'a', encoding='utf-8') as f:
                    f.write(line + '\n')
            except Exception as e:
                print(f'[DriveSync WARN] Failed to write progress.log: {e}', flush=True)

    def _atomic_save(self, trainer, filenames):
        if self.sync_dir is None:
            return
        tmp_local = Path('/root/autodl-tmp/_tmp_smamba_ckpt.ckpt')
        try:
            trainer.save_checkpoint(str(tmp_local))
            for fn in filenames:
                dst = self.sync_dir / fn
                tmp_dst = self.sync_dir / f'.{fn}.tmp'
                shutil.copy2(tmp_local, tmp_dst)
                os.replace(tmp_dst, dst)
        finally:
            if tmp_local.exists():
                try:
                    tmp_local.unlink()
                except Exception:
                    pass

    def _write_meta(self, step: int, lr: float, vram_gib: float):
        if self.sync_dir is None:
            return
        meta = {
            'step': int(step),
            'lr': float(lr),
            'peak_vram_gib': round(float(vram_gib), 3),
            'best_ap': self._best_ap,
            'updated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        tmp_meta = self.sync_dir / '.latest_step.json.tmp'
        tmp_meta.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        os.replace(tmp_meta, self.sync_dir / 'latest_step.json')

    def on_train_start(self, trainer, pl_module):
        if not trainer.is_global_zero or self.sync_dir is None:
            return
        self._t0 = time.time()
        self._start_step = int(trainer.global_step)
        self._last_logged_step = self._start_step
        self._last_saved_step = self._start_step
        self._append_log(
            f'TRAIN_START | start_step={self._start_step} | max_steps={trainer.max_steps} '
            f'| save_every={self.save_every} | log_every={self.log_every} | sync_dir={self.sync_dir}'
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero or self.sync_dir is None:
            return
        step = int(trainer.global_step)
        if step <= self._start_step:
            return

        lr = float(trainer.optimizers[0].param_groups[0]['lr']) if trainer.optimizers else 0.0
        vram_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

        if (step % self.log_every == 0 or step == trainer.max_steps) and step > self._last_logged_step:
            self._last_logged_step = step
            loss_val = None
            if isinstance(outputs, dict) and 'loss' in outputs:
                lv = outputs['loss']
                loss_val = float(lv.detach().item()) if torch.is_tensor(lv) else float(lv)
            elif torch.is_tensor(outputs):
                loss_val = float(outputs.detach().item())
            elapsed = max(1e-6, time.time() - (self._t0 or time.time()))
            done_steps = step - self._start_step
            sec_per_step = elapsed / max(1, done_steps)
            rem_steps = max(0, int(trainer.max_steps) - step)
            eta_hr = (rem_steps * sec_per_step) / 3600.0
            loss_str = f'{loss_val:.4f}' if loss_val is not None else 'n/a'
            self._append_log(
                f'STEP {step}/{trainer.max_steps} | loss={loss_str} | lr={lr:.6e} '
                f'| speed={sec_per_step:.2f}s/step | peak_vram={vram_gib:.2f}GiB | eta={eta_hr:.2f}h'
            )

        if step % self.save_every == 0 and step > self._last_saved_step:
            self._last_saved_step = step
            fns = ['latest_resume.ckpt']
            if step % 5000 == 0:
                fns.append(f'milestone_step_{step:06d}.ckpt')
            t_save = time.time()
            self._atomic_save(trainer, fns)
            self._write_meta(step=step, lr=lr, vram_gib=vram_gib)
            self._append_log(f'SYNC_CKPT step={step} | files={fns} | took={time.time()-t_save:.1f}s')

    def on_validation_end(self, trainer, pl_module):
        if getattr(trainer, 'sanity_checking', False):
            return
        if not trainer.is_global_zero or self.sync_dir is None:
            return
        step = int(trainer.global_step)
        if step <= 0:
            return
        metrics = {}
        for k, v in trainer.callback_metrics.items():
            if str(k).startswith('val/'):
                try:
                    metrics[str(k)] = round(float(v.detach().item() if torch.is_tensor(v) else v), 5)
                except Exception:
                    pass
        val_ap = metrics.get('val/AP', None)
        fns = ['latest_resume.ckpt']
        if val_ap is not None and (self._best_ap is None or val_ap > self._best_ap):
            self._best_ap = float(val_ap)
            fns.append('best_val_AP.ckpt')
        lr = float(trainer.optimizers[0].param_groups[0]['lr']) if trainer.optimizers else 0.0
        vram_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        self._atomic_save(trainer, fns)
        self._write_meta(step=step, lr=lr, vram_gib=vram_gib)
        self._append_log(f'VAL_END step={step} | metrics={metrics} | best_ap={self._best_ap} | synced={fns}')

    def on_train_end(self, trainer, pl_module):
        if not trainer.is_global_zero or self.sync_dir is None:
            return
        step = int(trainer.global_step)
        if step <= self._start_step:
            return
        lr = float(trainer.optimizers[0].param_groups[0]['lr']) if trainer.optimizers else 0.0
        vram_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        fns = ['latest_resume.ckpt', f'final_step_{step:06d}.ckpt']
        self._atomic_save(trainer, fns)
        self._write_meta(step=step, lr=lr, vram_gib=vram_gib)
        self._append_log(f'TRAIN_END step={step} | synced={fns}')
