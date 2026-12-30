"""Gradient and exact autograd Hessian quadratic forms of reconstruction MSE.
Real interleaved latent coordinates, output dimension normalization, 1/2 factor.
Both raw network output and the deployed [0,1]-clipped output are distinguished.
"""
import numpy as np
import torch

class LossTaylor:
 def __init__(self,codec,latent,image,batch_size=8):
  self.codec=codec;self.batch_size=batch_size;self.shape=tuple(latent.shape);self.device=codec.device
  self.z=torch.as_tensor(latent,device=self.device)
  self.target=torch.as_tensor(np.asarray(image,dtype=np.float32)/255.,device=self.device)
  self.base=torch.view_as_real(self.z[None]).repeat(batch_size,1,1,1,1).detach().requires_grad_(True)
  output=codec.decoder(torch.view_as_complex(self.base.contiguous()))
  self.gradients={};self.clean={}
  for name,value in [('raw',output),('clipped',output.clamp(0,1))]:
   loss=(value-self.target).square().mean((1,2,3))
   self.clean[name]=float(loss[0].detach())
   self.gradients[name]=torch.autograd.grad(loss.sum(),self.base,create_graph=True,retain_graph=True)[0]
 def evaluate(self,errors,actual=True):
  result={}
  for begin in range(0,len(errors),self.batch_size):
   e=np.asarray(errors[begin:begin+self.batch_size],np.complex64).reshape(-1,*self.shape);n=len(e)
   padded=np.zeros((self.batch_size,*self.shape),np.complex64);padded[:n]=e
   direction=torch.view_as_real(torch.as_tensor(padded,device=self.device))
   for name,g in self.gradients.items():
    hv=torch.autograd.grad(g,self.base,grad_outputs=direction,retain_graph=True)[0]
    values={'linear_'+name:(g.detach()*direction).flatten(1).sum(1), 'quadratic_'+name:.5*(hv*direction).flatten(1).sum(1)}
    for key,value in values.items():result.setdefault(key,[]).append(value[:n].detach().cpu().numpy())
   if actual:
    with torch.inference_mode():
     decoded=self.codec.decoder(self.z[None]+torch.as_tensor(padded,device=self.device))
     for name,value in [('raw',decoded),('clipped',decoded.clamp(0,1))]:
      loss=(value-self.target).square().mean((1,2,3))
      result.setdefault('delta_'+name,[]).append(loss[:n].cpu().numpy()-self.clean[name])
  return {k:np.concatenate(v).astype(np.float64) for k,v in result.items()}

class PiecewiseAffineLossTaylor:
 """Exact local MSE Hessian for the verified Conv/ReLU SemELIC decoder.

 For this piecewise-affine decoder, 1/2 e^T Hess(L) e = ||J e||^2 / D.
 Forward AD computes J e exactly; this is not a Gauss-Newton approximation.
 Actual finite-error loss may cross activation regions and differ from Taylor.
 """
 def __init__(self,codec,latent,image,batch_size=8):
  from models.SemELIC.block import ResidualBlock
  allowed=(torch.nn.Sequential,torch.nn.Conv2d,torch.nn.ConvTranspose2d,torch.nn.ReLU,ResidualBlock)
  for module in codec.decoder.g_s.modules():
   if not isinstance(module,allowed):raise TypeError(f'Unverified nonlinear decoder module: {type(module)}')
  assert isinstance(codec.decoder.dec_proj,torch.nn.Conv2d)
  self.codec=codec;self.shape=tuple(latent.shape);self.device=codec.device;self.batch_size=batch_size
  self.z=torch.as_tensor(latent,device=self.device);self.target=torch.as_tensor(np.asarray(image,dtype=np.float32)/255.,device=self.device)
  self.base=self.z[None].repeat(batch_size,1,1,1)
  with torch.no_grad():
   y=codec.decoder(self.base);self.clean={'raw':float((y[0]-self.target).square().mean()),'clipped':float((y[0].clamp(0,1)-self.target).square().mean())}
 def evaluate(self,errors,actual=True):
  result={}
  for begin in range(0,len(errors),self.batch_size):
   e=np.asarray(errors[begin:begin+self.batch_size],np.complex64).reshape(-1,*self.shape);n=len(e)
   padded=np.zeros((self.batch_size,*self.shape),np.complex64);padded[:n]=e
   direction=torch.as_tensor(padded,device=self.device)
   with torch.no_grad():
    y,jv=torch.func.jvp(self.codec.decoder,(self.base,),(direction,))
    mask=((y>=0)&(y<=1)).to(y.dtype)
    values={}
    if actual:decoded=self.codec.decoder(self.base+direction)
    for name,clean,j in [('raw',y,jv),('clipped',y.clamp(0,1),jv*mask)]:
     values['linear_'+name]=(2*(clean-self.target)*j).mean((1,2,3))
     values['quadratic_'+name]=j.square().mean((1,2,3))
     if actual:
      output=decoded if name=='raw' else decoded.clamp(0,1)
      values['delta_'+name]=(output-self.target).square().mean((1,2,3))-(clean-self.target).square().mean((1,2,3))
    for key,value in values.items():result.setdefault(key,[]).append(value[:n].cpu().numpy())
  return {k:np.concatenate(v).astype(np.float64) for k,v in result.items()}
