"""Alternate equally sized pre-scored negative blocks without resetting optimizer/LR."""
import types
from torch.utils.data import BatchSampler, SequentialSampler


class EpochBlockBatchSampler(BatchSampler):
    def __init__(self,dataset,batch_size,drop_last,factory,blocks=2):
        if blocks<2 or len(dataset)%blocks:
            raise ValueError('Equal nonempty epoch data blocks are required')
        super().__init__(SequentialSampler(dataset),batch_size,drop_last)
        self.dataset=dataset;self.blocks=blocks;self.block_size=len(dataset)//blocks
        if not self.block_size:raise ValueError('Empty epoch data block')
        self.factory=factory;self.epoch=0

    def set_epoch(self,epoch):self.epoch=int(epoch)

    def inner(self):
        offset=(self.epoch%self.blocks)*self.block_size
        sampler=self.factory(self.dataset.select(range(offset,offset+self.block_size)))
        if sampler is None:raise ValueError('Epoch blocks require an explicit batch sampler')
        if hasattr(sampler,'set_epoch'):sampler.set_epoch(self.epoch)
        return offset,sampler

    def __iter__(self):
        offset,sampler=self.inner()
        for batch in sampler:yield [offset+int(i) for i in batch]

    def __len__(self):return len(self.inner()[1])


def install_epoch_blocks(trainer,blocks):
    if trainer.args.world_size!=1:raise ValueError('Epoch blocks currently support one process only')
    original=trainer.get_batch_sampler
    def get_batch_sampler(self,dataset,batch_size,drop_last,valid_label_columns=None,generator=None,seed=0):
        def factory(subset):
            return original(subset,batch_size,drop_last,valid_label_columns,generator,seed)
        return EpochBlockBatchSampler(dataset,batch_size,drop_last,factory,blocks)
    trainer.get_batch_sampler=types.MethodType(get_batch_sampler,trainer)
    old_num_examples=trainer.num_examples
    def num_examples(self,dataloader):
        sampler=dataloader.batch_sampler
        while hasattr(sampler,'batch_sampler'):sampler=sampler.batch_sampler
        return sampler.block_size if isinstance(sampler,EpochBlockBatchSampler) else old_num_examples(dataloader)
    trainer.num_examples=types.MethodType(num_examples,trainer)
