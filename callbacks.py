import os
from pytorch_lightning import Callback


class TensorboardCallback(Callback):
    def __init__(self, train_log_dir, val_log_dir, summary_step):
        super().__init__()
        self.summary_step = int(summary_step)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if self.summary_step <= 0 or step % self.summary_step != 0:
            return
        metrics = dict(trainer.callback_metrics)
        loss = metrics.get('train_loss_step', metrics.get('train_loss'))
        acc = metrics.get('train_acc_step', metrics.get('train_acc'))
        logger = getattr(trainer, 'logger', None)
        if logger is None or not hasattr(logger, 'experiment'):
            return
        if loss is not None:
            logger.experiment.add_scalar('train/loss', float(loss), step)
        if acc is not None:
            logger.experiment.add_scalar('train/acc', float(acc), step)

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = dict(trainer.callback_metrics)
        step = int(trainer.global_step)
        loss = metrics.get('val_loss')
        acc = metrics.get('val_acc')
        logger = getattr(trainer, 'logger', None)
        if logger is None or not hasattr(logger, 'experiment'):
            return
        if loss is not None:
            logger.experiment.add_scalar('val/loss', float(loss), step)
        if acc is not None:
            logger.experiment.add_scalar('val/acc', float(acc), step)

    def on_fit_end(self, trainer, pl_module):
        pass


class WeightsSaver(Callback):
    def __init__(self, dirpath, every_n_steps, max_to_keep):
        super().__init__()
        self.dirpath = dirpath
        self.every_n_steps = int(every_n_steps)
        self.max_to_keep = int(max_to_keep)
        os.makedirs(self.dirpath, exist_ok=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if self.every_n_steps <= 0 or step == 0 or step % self.every_n_steps != 0:
            return
        filename = os.path.join(self.dirpath, f'step={step}.ckpt')
        trainer.save_checkpoint(filename)
        self._prune_old_checkpoints()

    def _prune_old_checkpoints(self):
        files = [os.path.join(self.dirpath, f) for f in os.listdir(self.dirpath) if f.endswith('.ckpt')]
        if len(files) <= self.max_to_keep:
            return
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        for f in files[self.max_to_keep:]:
            os.remove(f)
            
