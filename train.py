import os
import callbacks
import pytorch_lightning as pl
from config import config


class Train:
    def __init__(self, model_object, train_dataset, dev_dataset):
        self.train_loader = train_dataset
        self.dev_loader = dev_dataset
        self.model = model_object
        self.model_name = str(config['model_name'])
        models_dir = './models'
        model_root = os.path.join(models_dir, self.model_name)
        self.summary_dir = os.path.join(model_root, 'summaries')
        self.checkpoint_dir = os.path.join(model_root, 'checkpoints')
        os.makedirs(self.summary_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        train_summary_dir = os.path.join(self.summary_dir, 'train')
        val_summary_dir = os.path.join(self.summary_dir, 'dev')
        os.makedirs(train_summary_dir, exist_ok=True)
        os.makedirs(val_summary_dir, exist_ok=True)
        tp = config['train_params']
        self.checkpoint_callback = callbacks.WeightsSaver(self.checkpoint_dir, int(tp['latest_checkpoint_step']), int(tp['max_checkpoints_to_keep']))
        self.tboard_callback = callbacks.TensorboardCallback(train_summary_dir, val_summary_dir, int(tp['summary_step']))
        self.trainer = pl.Trainer(
            max_epochs=int(tp['epochs']),
            logger=False,
            callbacks=[self.checkpoint_callback, self.tboard_callback],
            log_every_n_steps=int(tp['summary_step']),
            default_root_dir=model_root
        )

    def _get_last_checkpoint(self):
        if not os.path.isdir(self.checkpoint_dir):
            return None
        candidates = [os.path.join(self.checkpoint_dir, f) for f in os.listdir(self.checkpoint_dir) if f.endswith('.ckpt')]
        if not candidates:
            return None
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return candidates[0]

    def train(self):
        last_ckpt = self._get_last_checkpoint()
        ckpt_path = last_ckpt if last_ckpt is not None else None
        self.trainer.fit(
            model=self.model,
            train_dataloaders=self.train_loader,
            val_dataloaders=self.dev_loader,
            ckpt_path=ckpt_path
        )
    