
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
        batch_size, seq_len = x0.shape
        t = t[:, None, None]
        
        probs = (t * self.pi).expand(batch_size, seq_len, self.vocab_length).clone()
        probs.scatter_add_(-1, x0[..., None], (1 - t).expand(batch_size, seq_len, 1))
        return probs

    def sample_from_probs(self, probs):
        """
        Sample from a probability distribution.
        """

        probs_flat = probs.view(-1, self.vocab_length)
        samples = torch.multinomial(probs_flat, num_samples=1, generator=self.generator)
        return samples.view(probs.shape[0], probs.shape[1])

    def q_sample(self, x_start, t):
        """
        Diffuse data for a given number of diffusion steps.
        Sample from q(x_t | x_0).
        
        Args:
            x_start: [B, L] original token indices
            t: [B] diffusion time for each sample
        Returns:
            samples: [B, L] sampled token indices
        """
        probs = self.q_probs(x_start, t)  # [B, L, K]
        return self.sample_from_probs(probs)

    def p_sample(self, logits):
        """
        Sample from p(x_{t-1} | x_t).
        """
        probs = torch.softmax(logits, dim=-1)
        return self.sample_from_probs(probs)

    @torch.inference_mode()
    def p_sample_loop(self, num_steps, num_tokens, model, batch_size, return_all_timesteps = False):
        """
        Samples a batch using diffusion model.
        """
        x = torch.randint(0, self.vocab_length, size=(batch_size, num_tokens), device=self.device, generator=self.generator)
        xs = [x]
        for i in range(num_steps):
            model_output = model(x)
            x = self.p_sample(model_output.logits)
            xs.append(x)
        
        ret = x if not return_all_timesteps else torch.stack(xs, dim=1)
        return ret


    def train_loss(self, model, x0):
        """
        Calculates loss for the given model, x0.
        """
        batch_size, seq_len = x0.shape
        t = 1 - torch.rand(size=(batch_size,), device=x0.device, generator=self.generator)  # [B]
        x_t = self.q_sample(x0, t)  # [B, L]
        model_output = model(x_t)  # [B, L, K]
        logits = model_output.logits
        
        # Compute per-token loss without reduction
        loss_per_token = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            x0.view(-1),
            reduction='none'
        )  # [B*L]

        loss_per_token = loss_per_token.view(batch_size, seq_len)
        loss = (t[:, None] * loss_per_token).mean()
        return loss