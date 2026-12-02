"""Benchmark-only opaque native LayerNorm kernels; model state keys are unchanged."""
import torch


@torch.library.custom_op('cot_perf::norm_forward',mutates_args=())
def norm_forward(x:torch.Tensor,w:torch.Tensor,b:torch.Tensor,eps:float)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    return torch.ops.aten.native_layer_norm.default(x,[w.numel()],w,b,eps)


@norm_forward.register_fake
def _(x,w,b,eps):
    dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
    shape=(*x.shape[:-1],1)
    return torch.empty_like(x),torch.empty(shape,device=x.device,dtype=dtype),torch.empty(shape,device=x.device,dtype=dtype)


@torch.library.custom_op('cot_perf::norm_backward',mutates_args=())
def norm_backward(dy:torch.Tensor,x:torch.Tensor,w:torch.Tensor,b:torch.Tensor,mean:torch.Tensor,rstd:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    return torch.ops.aten.native_layer_norm_backward.default(dy,x,[w.numel()],mean,rstd,w,b,[True,True,True])


@norm_backward.register_fake
def _(dy,x,w,b,mean,rstd):
    return torch.empty_like(x),torch.empty_like(w),torch.empty_like(b)


def setup(ctx,inputs,output):
    x,w,b,eps=inputs;y,mean,rstd=output
    ctx.save_for_backward(x,w,b,mean,rstd)
    ctx.mark_non_differentiable(mean,rstd)


def backward(ctx,dy,dmean,drstd):
    x,w,b,mean,rstd=ctx.saved_tensors
    dx,dw,db=norm_backward(dy,x,w,b,mean,rstd)
    return dx,dw,db,None


norm_forward.register_autograd(backward,setup_context=setup)


class NativeNorm(torch.nn.LayerNorm):
    def forward(self,x):
        return norm_forward(x,self.weight,self.bias,self.eps)[0]


def use_native(model,enabled):
    for module in model.modules():
        if isinstance(module,torch.nn.LayerNorm):
            module.__class__=NativeNorm if enabled else torch.nn.LayerNorm
