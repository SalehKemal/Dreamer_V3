from torch.optim import Optimizer
import torch


"""
LaProp optimizer with adaptive gradient clipping.
"""
class LaProp(Optimizer):
    def __init__(self, params, lr=4e-5, betas=(0.9, 0.999), eps=1e-20,clip=0.3,pmin=1e-3,warmup=1000):

        defaults = dict(lr=lr, betas=betas, eps=eps,clip=clip,pmin=pmin,warmup=warmup)
        super(LaProp, self).__init__(params, defaults)
        self.step_count=0

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        self.step_count+=1
        for group in self.param_groups:
            lr=group['lr']
            warmup=group['warmup']
            #slowly increase grad for stability during early training
            if warmup>0 and self.step_count<warmup:
                scale=self.step_count/float(warmup)
                lr=lr*scale
            beta1, beta2 = group['betas']
            eps=group['eps']
            clip=group['clip']
            pmin=group['pmin']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad

                # AGC
                p_norm=torch.norm(p.data)
                grad_norm=torch.norm(grad)

                #upper bound on grad norm
                pmin_tensor=torch.tensor(pmin, device=p.device)
                max_norm=clip*torch.maximum(p_norm,pmin_tensor)

                #enforce clipped grad
                if grad_norm>max_norm:
                    scale=max_norm/(grad_norm+1e-6)
                    grad.mul_(scale)


                # Laprop update
                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p.data)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
            
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=(1 - beta2))  # exp_avg_sq=B2*exp_avg_sq +(1-B2)*grad^2
                denom = exp_avg_sq.sqrt().add_(eps)  # sqrt exp_avg_sq
                step_of_this_grad = grad / denom   # normalize gradient 
                exp_avg.mul_(beta1).add_(step_of_this_grad, alpha=(1 - beta1)) # exp_avg= B1*exp_avg +(1-B1)*normalized grad
                p.data.add_(exp_avg, alpha=-lr) # p= p-lr*exp_avg
