
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm


class Diffusion:
    """
    Class that simulates Diffusion process.
    """
    def __init__(
        self,
        vocab_length: int,
        seed: int = 42,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ):
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.device = device

        self.vocab_length = vocab_length
        self.pi = torch.tensor([1/self.vocab_length] * self.vocab_length, device=device)

    def q_probs(self, x0, t):
        """
        Get mean and variance of distribution q(x_t | x_0).
        """
        probs = t * self.pi                         # [B, L, K]
        probs.scatter_add_(-1, x0[..., None], (1 - t))
        return probs

    def q_sample(self, x_start, t):
        """
        Diffuse data for a given number of diffusion steps.
        Sample from q(x_t | x_0).
        """
        probs = self.q_probs(x_start, t)
        return torch.multinomial(probs, num_samples=1, generator=self.generator)

    def p_sample(self, model_output):
        """
        Sample from p(x_{t-1} | x_t).
        """
        probs = torch.softmax(model_output, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=self.generator)

    @torch.inference_mode()
    def p_sample_loop(self, num_steps, num_tokens, model, batch_size):
        """
        Samples a batch using diffusion model.
        """
        x = torch.randint(0, self.vocab_length, size=(batch_size, num_tokens), device=self.device, generator=self.generator)
        for i in tqdm(range(num_steps)):
            model_output = model(x)
            x = self.p_sample(model_output)
        return x

    def train_loss(self, model, x0):
        """
        Calculates loss for the given model, x0.
        """
        t = 1 - torch.rand(size=(x0.size(0),), device=x0.device, generator=self.generator)
        x_t = self.q_sample(x0, t)
        model_output = model(x_t)
        loss = t * F.cross_entropy(model_output.view(-1, model_output.size(-1)), x0.view(-1))
        return loss