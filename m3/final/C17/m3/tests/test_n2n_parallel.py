"""Check independent initialization, gradients, sampling and predictions."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import torch
from c17.selfsup import configure, make_n2n, downsample_pair, n2n_loss
from c17.n2n_extended import phase_views, sampled_patch, predict
from c17.n2n_parallel import IndependentModels, sample_patches, independent_loss, predict_independent


class ParallelChecks(unittest.TestCase):
    def test_matches_independent_models(self):
        x = torch.rand(2,3,32,32, generator=torch.Generator().manual_seed(9))
        configure(681,2)
        models = IndependentModels(2)
        views, _ = phase_views(x,2)
        views = views.reshape(2,4,3,16,16)
        opt = torch.optim.Adam(models.parameters(),lr=.001)
        patches = []
        for _ in range(25):
            p = sample_patches(views,8)
            patches.append(p.clone())
            opt.zero_grad(set_to_none=True)
            loss,_ = independent_loss(models,p)
            loss.backward()
            opt.step()
        together = predict_independent(models,x,2,True)
        for index in range(2):
            configure(681,2)
            model = make_n2n()
            opt = torch.optim.Adam(model.parameters(),lr=.001)
            v,_ = phase_views(x[index:index+1],2)
            for step in range(25):
                p = sampled_patch(v,8)
                torch.testing.assert_close(p,patches[step][index:index+1],rtol=0,atol=0)
                a,b = downsample_pair(p)
                opt.zero_grad(set_to_none=True)
                n2n_loss(model,p,a,b).backward()
                opt.step()
            torch.testing.assert_close(together[index:index+1],predict(model,x[index:index+1],2,True),rtol=1e-4,atol=2e-5)
            extracted = make_n2n()
            extracted.load_state_dict(models.single_state(index))
            torch.testing.assert_close(together[index:index+1],predict(extracted,x[index:index+1],2,True),rtol=1e-5,atol=2e-6)

    def test_no_cross_crop_gradient(self):
        configure(681,2)
        model = IndependentModels(2)
        x = torch.rand(2,3,16,16)
        model(x)[0].square().mean().backward()
        for i in (0,2,4):
            layer = model.layers[i]
            width = layer.out_channels//2
            self.assertEqual(torch.count_nonzero(layer.weight.grad[width:]).item(),0)
            self.assertEqual(torch.count_nonzero(layer.bias.grad[width:]).item(),0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA-specific equivalence check')
    def test_cuda_matches_separate_model_and_resume(self):
        import io
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        x=torch.rand(2,3,32,32,generator=torch.Generator().manual_seed(9)).cuda()
        configure(681,2)
        group=IndependentModels(2).cuda()
        views,_=phase_views(x,2)
        views=views.reshape(2,4,3,16,16)
        opt=torch.optim.Adam(group.parameters(),lr=.001,foreach=False)
        saved=None
        for step in range(25):
            opt.zero_grad(set_to_none=True)
            loss,_=independent_loss(group,sample_patches(views,8))
            loss.backward();opt.step()
            if step==9:
                saved=io.BytesIO()
                torch.save(dict(model=group.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state()),saved)
        expected=predict_independent(group,x,2,True)
        saved.seek(0)
        checkpoint=torch.load(saved,map_location='cpu',weights_only=True)
        resumed=IndependentModels(2).cuda()
        resumed.load_state_dict(checkpoint['model'])
        opt=torch.optim.Adam(resumed.parameters(),lr=.001,foreach=False)
        opt.load_state_dict(checkpoint['optimizer'])
        torch.set_rng_state(checkpoint['rng'])
        for step in range(10,25):
            opt.zero_grad(set_to_none=True)
            loss,_=independent_loss(resumed,sample_patches(views,8))
            loss.backward();opt.step()
        torch.testing.assert_close(expected,predict_independent(resumed,x,2,True),atol=0,rtol=0)
        for index in range(2):
            configure(681,2)
            model=make_n2n().cuda()
            opt=torch.optim.Adam(model.parameters(),lr=.001,foreach=False)
            v,_=phase_views(x[index:index+1],2)
            for step in range(25):
                patch=sampled_patch(v,8)
                a,b=downsample_pair(patch)
                opt.zero_grad(set_to_none=True)
                n2n_loss(model,patch,a,b).backward();opt.step()
            torch.testing.assert_close(expected[index:index+1],predict(model,x[index:index+1],2,True),rtol=1e-4,atol=2e-5)


if __name__ == '__main__':
    unittest.main()
