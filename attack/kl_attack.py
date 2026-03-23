import torch
import torch.nn.functional as F
from tqdm import tqdm

class KLAttack:
    def __init__(self, model_wrapper, epsilon=16/255, alpha=2/255, steps=10, 
                 attack_mode="forward_kl", top_k=200, norm="Linf"):
        """
        Initialization for KL Divergence based Unsupervised Attack.
        
        Args:
            model_wrapper: UMMWrapper instance.
            epsilon: maximum perturbation bound (default 16/255).
            alpha: step size for PGD.
            steps: number of PGD iterations.
            attack_mode: "forward_kl" (Zero-forcing, Entropy max)
                         "reverse_kl" (Mode-seeking, Hallucination induction)
                         "js_div" (Symmetric modification)
            top_k: Top-K restriction across vocab dimension to avoid OOM for large vocabularies (>100k).
            norm: strictly "Linf".
        """
        self.model_wrapper = model_wrapper
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.attack_mode = attack_mode
        self.top_k = top_k
        self.norm = norm

    def calculate_divergence(self, logits_clean, logits_adv):
        """
        Compute objective using engineering truncated Top-N mechanism to save VRAM.
        logits dimension [B, S, V]
        """
        # Truncate sequence & vocab size: usually we only attack answer generation part
        # taking the last token predicting the next word, or average over all text sequence predicting tokens.
        # For simplification, we compute on the last sequence token or mean divergence.
        
        # Taking the mean along sequence dimension for unconstrained perturbation
        logits_c = logits_clean.mean(dim=1) # [B, V]
        logits_a = logits_adv.mean(dim=1)   # [B, V]

        # VRAM optimization: Only compute divergence on top_k tokens from clean logits
        # to ensure it fits in GPU for vocab size > 100,000
        if self.top_k is not None and self.top_k < logits_c.size(-1):
            val, idx = torch.topk(logits_c, self.top_k, dim=-1)
            # Gather corresponding adversarial logits
            logits_c = val
            logits_a = torch.gather(logits_a, -1, idx)

        # Softmax conversion
        P_clean = F.softmax(logits_c, dim=-1)
        P_adv   = F.softmax(logits_a, dim=-1)
        
        log_P_clean = F.log_softmax(logits_c, dim=-1)
        log_P_adv   = F.log_softmax(logits_a, dim=-1)

        if self.attack_mode == "forward_kl":
            # D_KL(P_clean || P_adv) = sum_x P_clean * log(P_clean / P_adv)
            loss = F.kl_div(log_P_adv, P_clean, reduction='batchmean')
        elif self.attack_mode == "reverse_kl":
            # D_KL(P_adv || P_clean) = sum_x P_adv * log(P_adv / P_clean)
            loss = F.kl_div(log_P_clean, P_adv, reduction='batchmean')
        elif self.attack_mode == "js_div":
            # JS(P, Q) = 1/2 KL(P || M) + 1/2 KL(Q || M) where M = 1/2(P + Q)
            M = 0.5 * (P_clean + P_adv)
            log_M = torch.log(M + 1e-8)
            loss1 = F.kl_div(log_M, P_clean, reduction='batchmean')
            loss2 = F.kl_div(log_M, P_adv, reduction='batchmean')
            loss = 0.5 * (loss1 + loss2)
        else:
            raise ValueError("Unsupported attack mode! Choose from 'forward_kl', 'reverse_kl', 'js_div'.")
            
        return loss

    def generate(self, pixel_values, input_ids, attention_mask=None):
        """
        Generates adversarial image perturbation.
        """
        # 1. Obtain anchor distribution P_clean without tracking gradients
        with torch.no_grad():
            logits_clean = self.model_wrapper.get_logits(pixel_values, input_ids, attention_mask)
        
        # Configure variables
        adv_pixel_values = pixel_values.clone().detach().to(pixel_values.device)
        
        # Initialize random perturbation within epsilon sphere
        noise = torch.empty_like(adv_pixel_values).uniform_(-self.epsilon, self.epsilon)
        adv_pixel_values = adv_pixel_values + noise
        adv_pixel_values = torch.clamp(adv_pixel_values, 0.0, 1.0)
        
        # 2. PGD Optimization loop
        for step in range(self.steps):
            adv_pixel_values.requires_grad = True
            
            # Forward pass
            logits_adv = self.model_wrapper.get_logits(adv_pixel_values, input_ids, attention_mask)
            
            # Objective
            loss = self.calculate_divergence(logits_clean.detach(), logits_adv)
            
            # Maximize divergence: we want gradient ascent for the perturbation
            # Notice we multiply loss by 1 here but during gradient update we add it. 
            self.model_wrapper.model.zero_grad()
            loss.backward()
            
            # 3. Constraint and projection (L-infinity)
            grad = adv_pixel_values.grad.data
            with torch.no_grad():
                # FGSM step
                adv_pixel_values = adv_pixel_values + self.alpha * grad.sign()
                
                # Projection to epsilon ball and image value range [0, 1]
                delta = adv_pixel_values - pixel_values
                delta = torch.clamp(delta, -self.epsilon, self.epsilon)
                adv_pixel_values = torch.clamp(pixel_values + delta, 0.0, 1.0)
                
            adv_pixel_values = adv_pixel_values.detach()
            
        return adv_pixel_values
