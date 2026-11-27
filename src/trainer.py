import os
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from src.scheduler import LinearWarmupCosineAnnealingLR

from .utils import UnsupervisedDataset
from .transforms import get_transforms
from .ssl_models import AbstractSSLModel
from .strategies import AbstractStrategy
from .optims import init_optim
from .probing import exec_probing
from .analyze_features import FeatureAnalyzer
from .analyze_gradients import GradientAnalyzer


class Trainer():

    def __init__(self,
                 ssl_model: AbstractSSLModel = None,
                 strategy: AbstractStrategy = None,
                 optim: str = 'SGD',
                 lr: float = 0.01,
                 momentum: float = 0.9,
                 weight_decay: float = 1e-4,
                 lars_eta: float = 0.005,
                 use_scheduler: bool = False,
                 scheduler_warmup_epochs: int = 5,
                 scheduler_min_lr: float = 0.0,
                 train_mb_size: int = 32,
                 train_epochs: int = 1,
                 mb_passes: int = 3,
                 device = 'cpu',
                 dataset_name: str = 'cifar100',
                 save_pth: str  = None,
                 save_model: bool = False,
                 transforms_type: str = 'common',
                 online_transforms: bool = True,
                 num_views: int = 2,
                 feature_analyzer: FeatureAnalyzer = None,
                 gradient_analyzer: GradientAnalyzer = None,
               ):
        
        if ssl_model is None:
            raise Exception(f'A SSL model is requred')            

        self.ssl_model = ssl_model
        self.strategy = strategy
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.lars_eta = lars_eta
        self.scheduler_warmup_epochs = scheduler_warmup_epochs
        self.scheduler_min_lr = scheduler_min_lr
        self.train_mb_size = train_mb_size
        self.train_epochs = train_epochs
        self.mb_passes = mb_passes
        self.device = device
        self.dataset_name = dataset_name
        self.save_pth = save_pth
        self.save_model = save_model
        self.transforms_type = transforms_type
        self.online_transforms = online_transforms
        self.num_views = num_views # == 2 for most Instance Discrimination methods, but can vary e.g. EMP
        self.feature_analyzer = feature_analyzer
        self.gradient_analyzer = gradient_analyzer

        self.model_and_strategy_name = self.strategy.get_name() + '_' + self.ssl_model.get_name()

        # Set up transforms - TODO: ADD TRANSFORMS FOR EMP
        if self.transforms_type == 'common':
            self.transforms = get_transforms(dataset=self.dataset_name, n_crops=num_views, online_transforms=self.online_transforms)
        else:
            raise Exception(f'Transforms type {self.transforms_type} not supported')

        # List of params to optimize
        self.params_to_optimize = self.ssl_model.get_params() + self.strategy.get_params()

        # Set up optimizer
        self.optimizer = init_optim(optim, self.params_to_optimize, lr=self.lr, momentum=self.momentum,
                                    weight_decay=self.weight_decay, lars_eta=self.lars_eta)

        if use_scheduler:
            self.scheduler = LinearWarmupCosineAnnealingLR(self.optimizer, warmup_epochs=self.scheduler_warmup_epochs,
                                                           max_epochs=self.train_epochs, eta_min=self.scheduler_min_lr,
                                                           warmup_start_lr=self.lr/self.scheduler_warmup_epochs if self.scheduler_warmup_epochs>0 else self.lr)
            with open(os.path.join(self.save_pth, 'scheduler.txt'), 'w') as f:
                f.write(f'exp,epoch,lr\n')
        else:
            self.scheduler = None


        if self.save_pth is not None:
            # Save model configuration
            with open(self.save_pth + '/config.txt', 'a') as f:
                # Write strategy hyperparameters
                f.write('\n')
                f.write('---- TRAINER CONFIG ----\n')
                f.write(f'optim: {optim}\n') 
                f.write(f'Learning Rate: {self.lr}\n')
                f.write(f'optim-momentum: {self.momentum}\n')
                f.write(f'weight_decay: {self.weight_decay}\n')
                if optim == 'lars':
                    f.write(f'lars_eta: {self.lars_eta}\n')
                if use_scheduler:
                    f.write(f'using cosine warmup scheduler\n')
                    f.write(f'scheduler_warmup_epochs: {self.scheduler_warmup_epochs}\n')
                    f.write(f'scheduler_min_lr: {self.scheduler_min_lr}\n')
                f.write(f'num_views: {self.num_views}\n')
                f.write(f'train_mb_size: {self.train_mb_size}\n')
                f.write(f'train_epochs: {self.train_epochs}\n')
                f.write(f'mb_passes: {self.mb_passes}\n')


                # Write loss file column names
                with open(os.path.join(self.save_pth, 'pretr_loss.csv'), 'a') as f:
                    f.write('loss,exp_idx,epoch,mb_idx,mb_pass\n')


    def train_experience(self, 
                         dataset,
                         exp_idx: int,
                         iid_intermediate_eval_dict: dict = {"status": False}, # Set to True to evaluate model at intermediate steps, contains vars for intermediate eval
                         ):
        # Prepare data
        if self.online_transforms:
            exp_data = UnsupervisedDataset(dataset)
        else:
            exp_data = UnsupervisedDataset(dataset, transforms=self.transforms)
        data_loader = DataLoader(exp_data, batch_size=self.train_mb_size, shuffle=True, drop_last=True, num_workers=8)

        if iid_intermediate_eval_dict["status"]:
            # Calculate number of total training steps
            tot_tr_steps = self.train_epochs * len(data_loader) * self.mb_passes
            tr_step_idx = 0
            eval_every_steps = int(tot_tr_steps / iid_intermediate_eval_dict["num_exps"])
            eval_idx = 0

        self.ssl_model.train()
        self.strategy.train()

        self.strategy.before_experience()
        
        for epoch in range(self.train_epochs):
            for mb_idx, stream_mbatch in enumerate(tqdm(data_loader)):
                if self.online_transforms:
                    stream_mbatch = stream_mbatch.to(self.device)
                else:
                    stream_mbatch = [x.to(self.device) for x in stream_mbatch]

                stream_mbatch = self.strategy.before_mb_passes(stream_mbatch)

                for k in range(self.mb_passes):
                    # Apply strategy modifications before forward pass (e.g. concat replay samples from buffer)
                    mbatch = self.strategy.before_forward(stream_mbatch)

                    # Apply transforms, obtains a list of tensors, each containing 1 view for every sample in the mbatch
                    if self.online_transforms:
                        x_views_list = self.transforms(mbatch)
                    else:
                        x_views_list = mbatch

                    x_views_list = self.strategy.after_transforms(x_views_list)

                    # Forward pass of SSL model (z: projector features, e: encoder features)
                    loss_batch, z_list, e_list = self.ssl_model(x_views_list)

                    # Strategy after forward pass
                    loss_strategy = self.strategy.after_forward(x_views_list, loss_batch, z_list, e_list)

                    # Analyze gradients using per-sample loss
                    if self.gradient_analyzer is not None:
                        buffer_losses = loss_strategy[:-len(stream_mbatch)]
                        stream_losses = loss_strategy[-len(stream_mbatch):]
                        self.gradient_analyzer.analyze_gradients(buffer_losses=buffer_losses, stream_losses=stream_losses,
                                                                 params=self.params_to_optimize, exp_idx=exp_idx, tr_step=mb_idx)

                    # If per-sample loss is returned, average it
                    if loss_strategy is not None and len(loss_strategy.shape)>0:
                        loss_strategy = loss_strategy.mean()

                    if loss_strategy is not None:
                        # Backward pass
                        self.optimizer.zero_grad()
                        loss_strategy.backward()
                        self.optimizer.step()
                    self.ssl_model.after_backward()
                    self.strategy.after_backward()

                    # Save loss, exp_idx, epoch, mb_idx and k in csv
                    if self.save_pth is not None and loss_strategy is not None:
                        with open(os.path.join(self.save_pth, 'pretr_loss.csv'), 'a') as f:
                            f.write(f'{loss_strategy.item()},{exp_idx},{epoch},{mb_idx},{k}\n')

                    # Check if have to evaluate IID model
                    if iid_intermediate_eval_dict["status"]:
                        tr_step_idx += 1
                        if tr_step_idx % eval_every_steps == 0:
                            exec_probing(kwargs=iid_intermediate_eval_dict["kwargs"], probes=iid_intermediate_eval_dict["probes"],
                                         probing_benchmark=iid_intermediate_eval_dict["benchmark"], encoder=self.ssl_model.get_encoder_for_eval(), 
                                         pretr_exp_idx=eval_idx, probing_tr_ratio_arr=iid_intermediate_eval_dict["probing_tr_ratio_arr"],
                                         save_pth=self.save_pth)
                            eval_idx += 1
                    self.ssl_model.train()
                    self.strategy.train()

                self.strategy.after_mb_passes()

                if self.feature_analyzer is not None:
                    if self.feature_analyzer.get_when_to_analyze(tr_step=mb_idx, total_steps=len(data_loader)):
                        # If strategy has buffer, then analyze features
                        if self.strategy.buffer is not None:
                            self.feature_analyzer.analyze_features(encoder=self.ssl_model.get_encoder_for_eval(),
                                                                                    buffer_data=self.strategy.buffer.get_buffer_data(),
                                                                                    exp_idx=exp_idx, tr_step=mb_idx,
                                                                                    projector=self.ssl_model.get_projector(),
                                                                                    buffer_loss=getattr(self.strategy.buffer, 'buffer_loss', None),
                                                                                    predictor=self.ssl_model.predictor if self.ssl_model.get_name() == 'simsiam' else None)
                        else:
                            print('>>> No buffer to analyze features') 
            

            # Update scheduler after each epoch
            if self.scheduler is not None:
                with open(os.path.join(self.save_pth, 'scheduler.txt'), 'a') as f:
                    f.write(f'{exp_idx},{epoch},{self.scheduler.get_last_lr()[0]}\n')
                self.scheduler.step()


        if hasattr(self.strategy, 'buffer') and self.strategy.buffer is not None:
            csv_buffer, buffer_metrics = self.strategy.buffer.end()
            if self.save_pth is not None:
                buff_pth = os.path.join(self.save_pth, 'buffer', f'exp{exp_idx}')
                if not os.path.exists(buff_pth):
                    os.makedirs(buff_pth)
                with open(os.path.join(buff_pth, 'buffer.csv'), 'w') as f:
                    f.write(csv_buffer)
                with open(os.path.join(buff_pth, 'buffer_metrics.txt'), 'w') as f:
                    f.write(buffer_metrics)


        # Save model and optimizer state
        if self.save_model and self.save_pth is not None:
            chkpt_pth = os.path.join(self.save_pth, 'checkpoints')
            if not os.path.exists(chkpt_pth):
                os.makedirs(chkpt_pth)
            torch.save({
                'model_state_dict': self.ssl_model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict()
            }, os.path.join(chkpt_pth, f'model_exp{exp_idx}.pth'))

        return self.ssl_model
