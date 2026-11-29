import unittest
import pandas as pd
import numpy as np
from src.common import DATA, TARGET
from src.data_collection import clean
class PipelineTests(unittest.TestCase):
    def test_clean(self):
        d=pd.DataFrame({'salary_usd':[100,100,-1,None],'job_title':['A','A','B','C']}); self.assertEqual(len(clean(d)),1)
    def test_inference(self):
        from src.predict import load,predict
        a=load(); row=pd.read_csv(DATA).iloc[0].to_dict(); self.assertTrue(np.isfinite(predict(row,a)))
if __name__=='__main__': unittest.main()
