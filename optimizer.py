from torch.optim import Optimizer
import torch


"""
LaProp optimizer with adaptive gradient clipping.

Same update as before, but written with torch._foreach_* ops so that all
parameters are processed in a handful of fused kernels and there is no
GPU->CPU synchronisation (the old `if grad_norm>max_norm:` forced one sync per
parameter tensor, i.e. ~60 syncs per world-model step).
"""
class LaProp(Optimizer):
    def __init__(self, params, lr=4e-5, betas=(0.9, 0.999), eps=1e-20,clip=0.3,pmin=1e-3,warmup=1000):

        defaults = dict(lr=lr, betas=betas, eps=eps,clip=clip,pmin=pmin,warmup=warmup)
        super(LaProp, self).__init__(params, defaults)
        self.step_count=0

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # checkpoints from before the GRU input padding (networks.rnn) have moments with fewer
        # input columns than the padded weight; pad them with zeros to match
        for group in self.param_groups:
            for p in group['params']:
                st=self.state.get(p,{})
                for k,v in st.items():
                    if torch.is_tensor(v) and v.dim()==2 and p.dim()==2 and v.shape[0]==p.shape[0] and v.shape[1]<p.shape[1]:
                        st[k]=torch.nn.functional.pad(v,(0,p.shape[1]-v.shape[1]))

    @torch.no_grad()
    def step(self, closure=None):
        self.step_count+=1
        for group in self.param_groups:
            lr=group['lr']
            warmup=group['warmup']
            #slowly increase grad for stability during early training
            if warmup>0 and self.step_count<warmup:
                lr=lr*(self.step_count/float(warmup))
            beta1, beta2 = group['betas']
            eps=group['eps']
            clip=group['clip']
            pmin=group['pmin']

            params=[p for p in group['params'] if p.grad is not None]
            if not params:
                continue
            grads=[p.grad for p in params]

            # AGC: grad *= max_norm/(grad_norm+1e-6) if grad_norm>max_norm, computed without a host sync
            p_norms=torch.stack(torch._foreach_norm(params))
            g_norms=torch.stack(torch._foreach_norm(grads))
            max_norms=clip*torch.clamp(p_norms,min=pmin)
            scales=torch.where(g_norms>max_norms,max_norms/(g_norms+1e-6),torch.ones_like(g_norms))
            torch._foreach_mul_(grads,list(scales.unbind(0)))

            # State initialization
            exp_avgs,exp_avg_sqs=[],[]
            for p in params:
                state=self.state[p]
                if len(state)==0:
                    state['exp_avg']=torch.zeros_like(p)      # EMA of normalized gradient
                    state['exp_avg_sq']=torch.zeros_like(p)   # EMA of squared gradient
                exp_avgs.append(state['exp_avg'])
                exp_avg_sqs.append(state['exp_avg_sq'])

            # exp_avg_sq=B2*exp_avg_sq +(1-B2)*grad^2
            torch._foreach_mul_(exp_avg_sqs,beta2)
            torch._foreach_addcmul_(exp_avg_sqs,grads,grads,value=1-beta2)
            # normalized grad = grad/(sqrt(exp_avg_sq)+eps)
            denom=torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_add_(denom,eps)
            step_of_this_grad=torch._foreach_div(grads,denom)
            # exp_avg= B1*exp_avg +(1-B1)*normalized grad
            torch._foreach_mul_(exp_avgs,beta1)
            torch._foreach_add_(exp_avgs,step_of_this_grad,alpha=1-beta1)
            # p= p-lr*exp_avg
            torch._foreach_add_(params,exp_avgs,alpha=-lr)
