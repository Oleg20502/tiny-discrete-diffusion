import torch
import numpy as np
import torch.nn as nn
from diffusion import Diffusion

class Trainer:
    def __init__(
        self,
        diffusion: Diffusion,
        model: nn.Module,
        train_iter, # iterable that yields (x, y)
        optimizer: torch.optim.Optimizer,
        steps: int,
        device: torch.device,
        log_every: int = 100,
    ):
        self.diffusion = diffusion

        self.train_iter = train_iter
        self.steps = steps
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.log_every = log_every


    def _run_step(self, x: torch.FloatTensor):
        """
        A single training step.
        Calculates loss for a single batch.
        Then performs a single optimizer step and returns loss.
        """
        x = x.to(self.device)
        self.optimizer.zero_grad()

        loss = self.diffusion.train_loss(self.model, x)

        loss.backward()
        self.optimizer.step()

        return loss

    def run_loop(self):
        """
        Training loop.
        """
        step = 0
        curr_loss_gauss = 0.0

        curr_count = 0
        while step < self.steps:
            x, _ = next(self.train_iter)
            batch_loss = self._run_step(x)

            curr_count += len(x)
            curr_loss_gauss += batch_loss.item() * len(x)

            if (step + 1) % self.log_every == 0:
                gloss = np.around(curr_loss_gauss / curr_count, 4)
                print(f'Step {(step + 1)}/{self.steps} Loss: {gloss}')
                curr_count = 0
                curr_loss_gauss = 0.0

            step += 1