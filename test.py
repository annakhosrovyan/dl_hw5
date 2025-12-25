import os
import pytorch_lightning as pl
from config import config


class Test:
    def __init__(self, model, dataset):
        self.model = model
        self.dataset = dataset

    def _last_checkpoint(self, checkpoint_dir):
        if not os.path.isdir(checkpoint_dir):
            return None
        candidates = [os.path.join(checkpoint_dir, f) for f in os.listdir(checkpoint_dir) if f.endswith('.ckpt')]
        if not candidates:
            return None
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return candidates[0]

    def test(self):
        model_name = str(config['model_name'])
        models_dir = './models'
        checkpoint_dir = os.path.join(models_dir, model_name, 'checkpoints')
        last_ckpt = self._last_checkpoint(checkpoint_dir)
        if last_ckpt is None:
            raise FileNotFoundError('No checkpoints found')
        trainer = pl.Trainer(logger=False, enable_checkpointing=False)
        results = trainer.test(model=self.model, dataloaders=self.dataset, ckpt_path=last_ckpt)
        if results:
            metrics = results[0]
            loss = metrics.get('test_loss')
            acc = metrics.get('test_acc')
            print('test_loss', loss)
            print('test_acc', acc)