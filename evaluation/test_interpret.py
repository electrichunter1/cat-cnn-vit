"""Meaningful checks for interpretation math, independent of downloaded photos."""
import unittest
import numpy as np
import torch
from evaluation.interpret import vit_rollout, occlusion, predict, make_model, gradcam

class InterpretationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(71)
        self.x=torch.randn(1,3,128,128)

    def test_rollout_forward_matches_original_and_normalizes(self):
        model=make_model('vit').eval()
        heat,logits,attention=vit_rollout(model,self.x)
        self.assertEqual(heat.shape,(8,8))
        self.assertEqual(len(attention),4)
        self.assertEqual(attention[0].shape,(1,4,65,65))
        np.testing.assert_allclose(heat.sum(),1,atol=1e-6)
        self.assertTrue(np.isfinite(heat).all())
        torch.testing.assert_close(logits,predict(model,self.x)[0],atol=2e-5,rtol=1e-5)

    def test_signed_occlusion_matches_direct_mask(self):
        model=make_model('cnn').eval()
        scores,margins,base=occlusion(model,self.x)
        masked=self.x.clone();masked[:,:,0:16,112:128]=0
        masked_logits,masked_score=predict(model,masked)
        np.testing.assert_allclose(scores[0,7],float(base.softmax(1)[0,1]-masked_score[0]),atol=1e-6)
        np.testing.assert_allclose(margins[0,7],float((base[:,1]-base[:,0]-(masked_logits[:,1]-masked_logits[:,0]))[0]),atol=1e-6)

    def test_gradcam_hook_cleanup_preserves_prediction_and_weights(self):
        model=make_model('cnn').eval()
        before={k:v.clone() for k,v in model.state_dict().items()}
        expected=predict(model,self.x)[0]
        cam,logits=gradcam(model,self.x)
        self.assertEqual(cam.shape,(16,16))
        self.assertTrue(np.isfinite(cam).all())
        self.assertTrue((cam>=0).all())
        self.assertEqual(len(model.features._forward_hooks),0)
        torch.testing.assert_close(expected,logits)
        for name,value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name],value),name)

if __name__=='__main__':unittest.main()
